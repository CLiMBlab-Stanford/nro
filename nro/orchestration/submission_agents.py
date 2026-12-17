"""Route Slurm submissions through per-user submission agents.

Slurm charges fairshare to the user who runs ``sbatch``. A submission agent is a
small Slurm job owned by one user. It polls the active scheduler for tasks, runs
``sbatch`` or ``scancel`` as its user, and reports the result. The scheduler
spreads worker submissions across live agents in proportion to each user's
fairshare, so the pool is not limited by the scheduler owner's priority.

When no agent is live, or outside a scheduler process, submissions run
``sbatch`` directly as the calling user.
"""

from __future__ import annotations

import getpass
import json
import random
import re
import subprocess
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

# An agent that has not polled for this long no longer receives tasks.
AGENT_LIVENESS_SECONDS = 30.0
# Agents poll this often while a scheduler is active.
AGENT_POLL_SECONDS = 2.0
# A task that no agent claims within this time moves to another agent.
CLAIM_TIMEOUT_SECONDS = 20.0
# A claimed task whose result does not arrive within this time fails.
RESULT_TIMEOUT_SECONDS = 180.0
# Fairshare scores are cached for this long.
SCORE_TTL_SECONDS = 60.0
# A user with zero fairshare still receives an occasional submission.
MINIMUM_SCORE = 0.01

DRAINED_USERS_KEY = "submission_drained_users"

_JOB_ID = re.compile(r"^[0-9]+(?:_[0-9]+)?$")
_USER = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}$")


class SubmissionRejected(RuntimeError):
    """Slurm, or the agent running it, rejected a submission."""


class NoSubmissionAgent(RuntimeError):
    """No eligible submission agent accepted the task."""


class AwaitingAgent(SubmissionRejected):
    """The scheduler's user left the pool and no other agent is live yet."""


def valid_user(value: object) -> str:
    """Return a validated OS user name."""
    text = str(value or "")
    if not _USER.fullmatch(text):
        raise ValueError(f"Invalid user name: {text!r}")
    return text


def valid_job_id(value: object) -> str:
    """Return a validated Slurm job identifier."""
    text = str(value or "")
    if not _JOB_ID.fullmatch(text):
        raise ValueError(f"Invalid Slurm job ID: {text!r}")
    return text


def parse_sbatch_output(stdout: str) -> str:
    """Return the job ID printed by ``sbatch --parsable``."""
    job_id = stdout.strip().split(";", 1)[0]
    if not job_id:
        raise SubmissionRejected(f"sbatch returned no job ID: {stdout!r}")
    return job_id


def sbatch_command(script: Path | str, *, dependency: str | None = None) -> list[str]:
    """Return the ``sbatch`` argument vector for one script."""
    command = ["sbatch", "--parsable"]
    if dependency:
        command.append(f"--dependency=afterany:{valid_job_id(dependency)}")
    command.append(str(script))
    return command


def run_sbatch(script: Path | str, *, dependency: str | None = None) -> str:
    """Submit a script as the current user and return its job ID."""
    try:
        result = subprocess.run(
            sbatch_command(script, dependency=dependency),
            check=True,
            text=True,
            capture_output=True,
        )
    except subprocess.CalledProcessError as error:
        detail = (error.stderr or error.stdout or "").strip()
        raise SubmissionRejected(
            detail or f"sbatch exited with status {error.returncode}"
        ) from error
    return parse_sbatch_output(result.stdout)


def run_scancel(job_ids: Iterable[str], *, pending_only: bool = False) -> dict[str, str | None]:
    """Cancel jobs as the current user; map each job to an error or ``None``.

    With ``pending_only``, a job that has already started is left running.
    """
    outcome: dict[str, str | None] = {}
    state = ["--state=PENDING"] if pending_only else []
    for job_id in job_ids:
        try:
            result = subprocess.run(
                ["scancel", *state, valid_job_id(job_id)],
                text=True,
                capture_output=True,
                timeout=30,
            )
        except (OSError, ValueError, subprocess.TimeoutExpired) as error:
            outcome[str(job_id)] = str(error)
            continue
        outcome[job_id] = (
            None
            if result.returncode == 0
            else (result.stderr.strip() or result.stdout.strip() or "scancel failed")
        )
    return outcome


def fairshare_score(user: str, account: str | None = None) -> float | None:
    """Return the user's Slurm fairshare factor, or ``None`` if unknown.

    A user has one factor per Slurm account. Workers are submitted under the
    site account, so its factor is the one that sets their priority. Without
    an account, the user's highest factor is returned.
    """
    try:
        result = subprocess.run(
            [
                "sshare",
                "--noheader",
                "--parsable2",
                "--Users",
                "--users",
                user,
                "--format",
                "Account,User,FairShare",
            ],
            text=True,
            capture_output=True,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    values = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split("|")]
        if len(parts) != 3 or parts[1] != user:
            continue
        if account and parts[0] != account:
            continue
        try:
            values.append(float(parts[2]))
        except ValueError:
            continue
    return max(values) if values else None


def job_owners(job_ids: Iterable[str]) -> dict[str, str]:
    """Return the Slurm owner of each queued or running job that Slurm reports."""
    ids = [valid_job_id(job_id) for job_id in job_ids]
    if not ids:
        return {}
    try:
        result = subprocess.run(
            ["squeue", "--noheader", "--jobs", ",".join(ids), "--format", "%i %u"],
            text=True,
            capture_output=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {}
    owners = {}
    for line in result.stdout.splitlines():
        parts = line.split()
        if len(parts) == 2:
            owners[parts[0]] = parts[1]
    return owners


@dataclass
class _Agent:
    user: str
    token: str
    job_id: str
    last_seen: float
    tasks: deque = field(default_factory=deque)


@dataclass
class _Task:
    id: str
    user: str
    payload: dict[str, Any]
    claimed: bool = False
    result: dict[str, Any] | None = None
    done: threading.Event = field(default_factory=threading.Event)


class SubmissionBroker:
    """Hold live agents and their pending tasks inside one scheduler process.

    The broker keeps no durable state. Worker reservations are durable in the
    registry, so a scheduler that dies mid-task leaves a prepared submission
    that the next scheduler abandons, as it would after a direct ``sbatch``.
    """

    def __init__(
        self,
        *,
        drained: Iterable[str] = (),
        persist_drained=None,
        score=fairshare_score,
        clock=time.monotonic,
        rng: random.Random | None = None,
        owner: str | None = None,
    ) -> None:
        """Create an empty broker.

        ``drained`` lists users who left the pool, and ``persist_drained``
        saves that list after each change. ``score`` returns a user's fairshare
        or ``None``. ``owner`` is the scheduler's OS user.
        """
        self._lock = threading.Lock()
        self.owner = owner or getpass.getuser()
        # Called with a user name when that user's agent starts polling.
        self.on_join = None
        self._agents: dict[str, _Agent] = {}
        self._tasks: dict[str, _Task] = {}
        self._drained = set(drained)
        self._persist_drained = persist_drained
        self._score = score
        self._scores: dict[str, tuple[float | None, float]] = {}
        self._clock = clock
        self._rng = rng or random.Random()
        self.retiring = False

    # Agent protocol -----------------------------------------------------

    def poll(self, *, user: str, token: str, job_id: str) -> dict[str, Any]:
        """Record an agent poll and hand it every queued task."""
        user = valid_user(user)
        now = self._clock()
        joined = False
        with self._lock:
            agent = self._agents.get(user)
            if agent is None or agent.token != token:
                if agent is not None:
                    self._requeue_locked(agent)
                agent = _Agent(user, str(token), str(job_id), now)
                self._agents[user] = agent
                joined = True
            elif now - agent.last_seen > AGENT_LIVENESS_SECONDS:
                joined = True
            agent.last_seen = now
            agent.job_id = str(job_id)
            rejoined = user in self._drained
            self._drained.discard(user)
            tasks = []
            while agent.tasks:
                task = agent.tasks.popleft()
                if task.done.is_set():
                    continue
                task.claimed = True
                tasks.append({"id": task.id, **task.payload})
        if rejoined:
            self._save_drained()
        if (joined or rejoined) and self.on_join is not None:
            self.on_join(user)
        return {"tasks": tasks, "interval": AGENT_POLL_SECONDS}

    def report(self, *, user: str, token: str, task_id: str, result: dict[str, Any]) -> None:
        """Record the outcome of one claimed task."""
        with self._lock:
            task = self._tasks.get(str(task_id))
            agent = self._agents.get(user)
            if task is None or task.user != user or agent is None or agent.token != token:
                return
            task.result = dict(result)
            task.done.set()

    # Pool membership ----------------------------------------------------

    def live_users(self) -> list[str]:
        """Return users whose agents have polled recently and are not drained."""
        now = self._clock()
        with self._lock:
            return sorted(
                user
                for user, agent in self._agents.items()
                if now - agent.last_seen <= AGENT_LIVENESS_SECONDS and user not in self._drained
            )

    def drained_users(self) -> set[str]:
        """Return users who left the pool with ``nro stop --user``."""
        with self._lock:
            return set(self._drained)

    def is_drained(self, user: str | None) -> bool:
        """Return whether a user's workers should stop claiming new work."""
        if self.retiring:
            return True
        with self._lock:
            return bool(user) and user in self._drained

    def rejoin(self, user: str) -> None:
        """Return a user to the pool, as every ``nro run`` does."""
        user = valid_user(user)
        with self._lock:
            if user not in self._drained:
                return
            self._drained.discard(user)
        self._save_drained()

    def drain(self, user: str) -> None:
        """Remove a user from the pool until their next ``nro run``."""
        user = valid_user(user)
        with self._lock:
            self._drained.add(user)
            agent = self._agents.pop(user, None)
            if agent is not None:
                self._requeue_locked(agent)
        self._save_drained()

    def _requeue_locked(self, agent: _Agent) -> None:
        # Unclaimed tasks fail fast so the caller can try another agent.
        while agent.tasks:
            task = agent.tasks.popleft()
            if not task.claimed and not task.done.is_set():
                task.result = {"unclaimed": True}
                task.done.set()

    def _save_drained(self) -> None:
        if self._persist_drained is not None:
            self._persist_drained(sorted(self.drained_users()))

    # Routing ------------------------------------------------------------

    def factor(self, user: str) -> float | None:
        """Return the user's cached Slurm fairshare factor, or ``None`` if unknown."""
        now = self._clock()
        cached = self._scores.get(user)
        if cached is not None and now - cached[1] <= SCORE_TTL_SECONDS:
            return cached[0]
        value = self._score(user)
        factor = None if value is None else float(value)
        self._scores[user] = (factor, now)
        return factor

    def score(self, user: str) -> float:
        """Return the routing score for one user."""
        factor = self.factor(user)
        # Without sshare data every user counts equally.
        return 1.0 if factor is None else max(factor, MINIMUM_SCORE)

    def ranked(self, *, exclude: Iterable[str] = ()) -> list[str]:
        """Return live users, highest score first."""
        excluded = set(exclude)
        users = [user for user in self.live_users() if user not in excluded]
        return sorted(users, key=lambda user: (-self.score(user), user))

    def choose(self, *, exclude: Iterable[str] = ()) -> str | None:
        """Pick a live user with probability proportional to their score."""
        excluded = set(exclude)
        users = [user for user in self.live_users() if user not in excluded]
        if not users:
            return None
        weights = [self.score(user) for user in users]
        return self._rng.choices(users, weights=weights, k=1)[0]

    def run(
        self,
        payload: dict[str, Any],
        *,
        user: str | None = None,
        exclude: Iterable[str] = (),
        claim_timeout: float = CLAIM_TIMEOUT_SECONDS,
        result_timeout: float = RESULT_TIMEOUT_SECONDS,
    ) -> tuple[str, dict[str, Any]]:
        """Run one task on an agent and return the user and the agent's result.

        ``user`` pins the task to one user's agent. Otherwise the broker picks
        users by score and moves an unclaimed task to the next candidate.
        Raises ``NoSubmissionAgent`` when no agent claims the task.
        """
        tried = set(exclude)
        while True:
            target = user if user is not None else self.choose(exclude=tried)
            if target is None:
                raise NoSubmissionAgent("No live submission agent claimed the task")
            tried.add(target)
            task = _Task(uuid.uuid4().hex, target, dict(payload))
            with self._lock:
                agent = self._agents.get(target)
                if agent is None or target in self._drained:
                    if user is not None:
                        raise NoSubmissionAgent(f"No live submission agent for {target}")
                    continue
                self._tasks[task.id] = task
                agent.tasks.append(task)
            try:
                deadline = self._clock() + claim_timeout
                while not task.done.wait(0.05):
                    with self._lock:
                        claimed = task.claimed
                        if not claimed and self._clock() >= deadline:
                            task.result = {"unclaimed": True}
                            task.done.set()
                            agent = self._agents.get(target)
                            if agent is not None and task in agent.tasks:
                                agent.tasks.remove(task)
                            break
                    if claimed:
                        if not task.done.wait(result_timeout):
                            raise SubmissionRejected(
                                f"Submission agent for {target} did not report a result"
                            )
                        break
            finally:
                with self._lock:
                    self._tasks.pop(task.id, None)
            result = task.result or {}
            if result.get("unclaimed"):
                if user is not None:
                    raise NoSubmissionAgent(f"Submission agent for {target} did not respond")
                continue
            return target, result


_BROKER: SubmissionBroker | None = None


def install_broker(broker: SubmissionBroker | None) -> None:
    """Install the scheduler process's broker, or remove it with ``None``."""
    global _BROKER
    _BROKER = broker


def current_broker() -> SubmissionBroker | None:
    """Return the scheduler process's broker, if one is installed."""
    return _BROKER


def load_drained_users(registry) -> list[str]:
    """Read users who left the pool from scheduler metadata."""
    with registry.connection() as db:
        row = db.execute("SELECT value FROM metadata WHERE key=?", (DRAINED_USERS_KEY,)).fetchone()
    if row is None:
        return []
    try:
        return [valid_user(user) for user in json.loads(row[0])]
    except (TypeError, ValueError):
        return []


def save_drained_users(registry, users: list[str]) -> None:
    """Persist users who left the pool so a replacement scheduler honors it."""
    with registry.connection(write=True) as db:
        db.execute(
            "INSERT INTO metadata(key,value) VALUES (?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (DRAINED_USERS_KEY, json.dumps(sorted(users))),
        )


def submit(
    script: Path | str,
    *,
    dependency: str | None = None,
    dependency_owner: str | None = None,
) -> str:
    """Submit one worker script and return its Slurm job ID.

    Inside a scheduler with live agents, the submission runs on an agent picked
    by fairshare. A dependency on an existing job goes to that job's owner when
    the owner has a live agent; otherwise the job is submitted without the
    dependency, because Slurm may refuse dependencies across users. With no
    live agent, ``sbatch`` runs as the scheduler's user.
    """
    broker = current_broker()
    if broker is not None and broker.retiring:
        raise SubmissionRejected("The scheduler is retiring and accepts no new workers")
    if broker is None:
        return run_sbatch(script, dependency=dependency)
    if not broker.live_users():
        if broker.is_drained(broker.owner):
            raise AwaitingAgent("Waiting for a submission agent to start")
        return run_sbatch(script, dependency=dependency)
    payload: dict[str, Any] = {"kind": "sbatch", "script": str(script)}
    user = None
    if dependency:
        if dependency_owner and dependency_owner in broker.live_users():
            user = dependency_owner
            payload["dependency"] = valid_job_id(dependency)
    try:
        _target, result = broker.run(payload, user=user)
    except NoSubmissionAgent:
        if user is not None:
            return submit(script)
        if broker.is_drained(broker.owner):
            raise AwaitingAgent("No submission agent accepted the worker") from None
        return run_sbatch(script, dependency=dependency)
    if result.get("error"):
        raise SubmissionRejected(str(result["error"]))
    return valid_job_id(result.get("job_id"))


def cancel(job_ids: Iterable[str]) -> dict[str, str | None]:
    """Cancel jobs, routing each to its owner's agent when needed.

    Returns each job's error message, or ``None`` when ``scancel`` succeeded.
    """
    ids = [valid_job_id(job_id) for job_id in job_ids]
    broker = current_broker()
    me = getpass.getuser()
    if broker is None:
        return run_scancel(ids)
    owners = job_owners(ids)
    outcome: dict[str, str | None] = {}
    by_owner: dict[str, list[str]] = {}
    for job_id in ids:
        by_owner.setdefault(owners.get(job_id, me), []).append(job_id)
    for owner, owned in by_owner.items():
        if owner == me:
            outcome.update(run_scancel(owned))
            continue
        try:
            _target, result = broker.run({"kind": "scancel", "job_ids": owned}, user=owner)
        except (NoSubmissionAgent, SubmissionRejected) as error:
            outcome.update({job_id: f"owned by {owner}: {error}" for job_id in owned})
            continue
        errors = result.get("errors") or {}
        outcome.update({job_id: errors.get(job_id) for job_id in owned})
    return outcome
