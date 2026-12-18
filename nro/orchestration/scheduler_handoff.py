"""Remove one user from the pool and hand the scheduler to another user.

``nro stop --user`` sends ``stop_user`` to the active scheduler. The scheduler
removes the user from the pool and, if that user owns the scheduler, either
hands it to the live agent with the highest fairshare or retires it.

A handoff keeps the old scheduler serving until the replacement controller is
running. The replacement then waits for the launch claim, which the old
scheduler transfers to it when it exits, so no client or worker can start a
third controller in between.
"""

from __future__ import annotations

import getpass
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from nro.engine.io import atomic_write_json, read_json
from nro.orchestration import slurm_jobs
from nro.orchestration.control_paths import ControlPaths
from nro.orchestration.submission_agents import (
    NoSubmissionAgent,
    SubmissionBroker,
    SubmissionRejected,
    run_scancel,
    valid_job_id,
    valid_user,
)

# The old scheduler waits this long for its replacement to start.
HANDOFF_TIMEOUT_SECONDS = 30 * 60.0
# The replacement waits this much longer than the old scheduler.
HANDOFF_WAIT_MARGIN_SECONDS = 15 * 60.0
# A retiring scheduler stops waiting for workers to exit after this long.
RETIRE_NOW_TIMEOUT_SECONDS = 5 * 60.0
# A scheduler submits its successor after this fraction of its time limit.
RENEWAL_FRACTION = 0.75
# A renewing scheduler hands its claim to a still-queued successor this long
# before its own limit, so clients wait for the successor instead of
# submitting another controller.
RENEWAL_MARGIN_SECONDS = 10 * 60.0
# After a successor fails or cannot be submitted, renewal retries this much later.
RENEWAL_RETRY_SECONDS = 10 * 60.0
# Renewal stops after this many successors end before taking over.
RENEWAL_FAILURE_LIMIT = 3


def _ready_path(control: Path, token: str) -> Path:
    return ControlPaths(control).service / f"handoff-ready-{token}"


def read_handoff(control: Path) -> dict[str, Any] | None:
    """Read the current handoff record, if any."""
    try:
        value = read_json(ControlPaths(control).service_handoff)
    except (FileNotFoundError, ValueError, OSError):
        return None
    return value if isinstance(value, dict) else None


def _write_handoff(control: Path, record: dict[str, Any]) -> None:
    atomic_write_json(
        ControlPaths(control).service_handoff, record, sort_keys=True, mode=0o664, durable=True
    )


def clear_handoff(control: Path, token: str) -> None:
    """Remove the handoff record and ready marker that name ``token``."""
    record = read_handoff(control)
    if record and record.get("to") == token:
        ControlPaths(control).service_handoff.unlink(missing_ok=True)
    _ready_path(control, token).unlink(missing_ok=True)


def abandon_handoff(control: Path, from_token: str) -> None:
    """Remove a handoff record written by ``from_token``, if one remains."""
    record = read_handoff(control)
    if record and record.get("from") == from_token:
        ControlPaths(control).service_handoff.unlink(missing_ok=True)


def transfer_launch(control: Path, *, from_token: str, to_token: str, job_id: str) -> None:
    """Give the launch claim held by ``from_token`` to the replacement controller.

    The old controller's lease is removed first, so the replacement can
    activate as soon as it sees its token in the launch record.
    """
    from nro.orchestration.scheduler_bus import read_launch

    paths = ControlPaths(control)
    try:
        active = read_json(paths.service_active)
    except FileNotFoundError:
        active = None
    if active and active.get("token") == from_token:
        paths.service_active.unlink(missing_ok=True)
    owner = paths.service_launch / "owner.json"
    record = read_launch(control)
    if not record or record.get("token") != from_token:
        raise RuntimeError("Controller launch ownership changed before the handoff")
    # The replacement has not served yet; its own activation marks it.
    record.pop("activated_at", None)
    record.update(
        token=to_token,
        job_id=valid_job_id(job_id),
        created_at=time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
        handed_off_from=from_token,
    )
    atomic_write_json(owner, record, sort_keys=True, mode=0o664, durable=True)


def await_handoff(control: Path, token: str, *, progress: Callable[[str], None]) -> None:
    """Wait for a handoff that names this controller, if there is one.

    Returns at once when this controller already holds the launch claim or no
    handoff names it. Raises ``RuntimeError`` if the old scheduler never
    transfers the claim.
    """
    from nro.orchestration.scheduler_bus import read_launch

    launch = read_launch(control)
    if launch and launch.get("token") == token:
        clear_handoff(control, token)
        return
    handoff = read_handoff(control)
    if not handoff or handoff.get("to") != token:
        return
    progress("Waiting for the previous scheduler to hand off")
    _ready_path(control, token).touch()
    deadline = time.monotonic() + HANDOFF_TIMEOUT_SECONDS + HANDOFF_WAIT_MARGIN_SECONDS
    while time.monotonic() < deadline:
        launch = read_launch(control)
        if launch and launch.get("token") == token:
            clear_handoff(control, token)
            return
        handoff = read_handoff(control)
        if not handoff or handoff.get("to") != token:
            raise RuntimeError("The scheduler handoff was abandoned")
        time.sleep(1.0)
    raise RuntimeError("The previous scheduler did not hand off in time")


class Handoff:
    """Track one user's departure from the pool inside the scheduler process."""

    def __init__(
        self,
        *,
        control: Path,
        token: str,
        broker: SubmissionBroker,
        write_controller: Callable[[str], Path],
        request_stop: Callable[[dict[str, Any] | None], None],
    ) -> None:
        """Bind the scheduler token, broker, and callbacks used by a handoff.

        ``write_controller`` writes a controller script for a new launch token.
        ``request_stop`` stops the scheduler so teardown can transfer its claim.
        """
        self.control = control
        self.token = token
        self.broker = broker
        self.write_controller = write_controller
        self.request_stop = request_stop
        self.thread: threading.Thread | None = None
        self.target: dict[str, Any] | None = None
        self.retire_deadline: float | None = None
        self._starting = threading.Lock()
        self.starter: threading.Thread | None = None
        self.renewal_failures = 0

    def start(self, *, departing: str, now: bool) -> str | None:
        """Submit a replacement controller through another user's agent.

        Returns the user whose agent submitted it, or ``None`` when no other
        user's agent accepted or another handoff is already starting.
        """
        if not self._starting.acquire(blocking=False):
            return None
        try:
            if self.target is not None:
                return self.target["user"]
            return self._start(departing=departing, now=now)
        finally:
            self._starting.release()

    def start_or_retire(self, *, departing: str, now: bool) -> None:
        """Hand off to another agent, or retire if none accepts."""
        if self.start(departing=departing, now=now) is None and self.target is None:
            self.retire(now=now)

    def start_in_background(self, *, departing: str, now: bool) -> None:
        """Run ``start_or_retire`` without blocking the caller's request."""
        self.starter = threading.Thread(
            target=self.start_or_retire,
            kwargs={"departing": departing, "now": now},
            name="scheduler-handoff-start",
            daemon=True,
        )
        self.starter.start()

    def _start(self, *, departing: str, now: bool) -> str | None:
        candidates = self.broker.ranked(exclude={departing})
        for user in candidates:
            new_token = uuid.uuid4().hex
            script = self.write_controller(new_token)
            _write_handoff(
                self.control,
                {"from": self.token, "to": new_token, "user": user, "job_id": ""},
            )
            try:
                _target, result = self.broker.run(
                    {"kind": "sbatch", "script": str(script)}, user=user
                )
                if result.get("error"):
                    raise SubmissionRejected(str(result["error"]))
                job_id = valid_job_id(result.get("job_id"))
            except (NoSubmissionAgent, SubmissionRejected, ValueError) as error:
                print(f"WARNING: handoff to {user} failed: {error}", flush=True)
                clear_handoff(self.control, new_token)
                continue
            self.target = {"token": new_token, "job_id": job_id, "user": user}
            _write_handoff(
                self.control,
                {"from": self.token, "to": new_token, "user": user, "job_id": job_id},
            )
            self.thread = threading.Thread(
                target=self._wait_for_replacement,
                args=(0.0 if now else HANDOFF_TIMEOUT_SECONDS,),
                name="scheduler-handoff",
                daemon=True,
            )
            self.thread.start()
            return user
        return None

    def _wait_for_replacement(self, timeout: float) -> None:
        target = self.target
        assert target is not None
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if _ready_path(self.control, target["token"]).exists():
                break
            if slurm_jobs.job_terminal(target["job_id"]) is True:
                print("Replacement scheduler ended before the handoff; retiring", flush=True)
                clear_handoff(self.control, target["token"])
                self.target = None
                self.retire(now=False)
                return
            time.sleep(2.0)
        print(f"Handing the scheduler to {target['user']} (job {target['job_id']})", flush=True)
        self.request_stop(target)

    def renew(self, *, submit: Callable[[Path], str], deadline: float) -> bool:
        """Submit this user's successor controller and hand off when it starts.

        ``submit`` runs ``sbatch`` for a controller script and returns its job
        ID. ``deadline`` is the monotonic time at which the claim passes to the
        successor even if it is still queued. Returns whether a successor was
        submitted.
        """
        if not self._starting.acquire(blocking=False):
            return False
        try:
            if self.target is not None or self.broker.retiring:
                return False
            new_token = uuid.uuid4().hex
            owner = self.broker.owner
            try:
                script = self.write_controller(new_token)
                _write_handoff(
                    self.control,
                    {"from": self.token, "to": new_token, "user": owner, "job_id": ""},
                )
                job_id = valid_job_id(submit(script))
            except (OSError, RuntimeError, ValueError) as error:
                print(f"WARNING: could not submit a successor scheduler: {error}", flush=True)
                clear_handoff(self.control, new_token)
                return False
            self.target = {"token": new_token, "job_id": job_id, "user": owner, "renewal": True}
            _write_handoff(
                self.control,
                {"from": self.token, "to": new_token, "user": owner, "job_id": job_id},
            )
            print(f"Submitted successor scheduler (job {job_id})", flush=True)
            self.thread = threading.Thread(
                target=self._wait_for_successor,
                args=(deadline,),
                name="scheduler-renewal",
                daemon=True,
            )
            self.thread.start()
            return True
        finally:
            self._starting.release()

    def _wait_for_successor(self, deadline: float) -> None:
        target = self.target
        assert target is not None
        while time.monotonic() < deadline:
            if self.target is not target:
                return
            if _ready_path(self.control, target["token"]).exists():
                print(
                    f"Handing the scheduler to its successor (job {target['job_id']})", flush=True
                )
                self.request_stop(target)
                return
            if slurm_jobs.job_terminal(target["job_id"]) is True:
                print(
                    f"WARNING: successor scheduler job {target['job_id']} ended before taking over",
                    flush=True,
                )
                clear_handoff(self.control, target["token"])
                self.renewal_failures += 1
                self.target = None
                return
            time.sleep(2.0)
        if self.target is target:
            print(
                f"Handing the launch claim to queued successor job {target['job_id']} "
                "before this scheduler's time limit",
                flush=True,
            )
            self.request_stop(target)

    def cancel_renewal(self) -> None:
        """Cancel a successor that will not receive the claim."""
        target = self.target
        if not target or not target.get("renewal"):
            return
        self.target = None
        clear_handoff(self.control, target["token"])
        error = run_scancel([target["job_id"]]).get(target["job_id"])
        if error:
            print(f"WARNING: could not cancel successor job {target['job_id']}: {error}")

    def retire(self, *, now: bool) -> None:
        """Stop supplying workers and exit once the pool is empty."""
        self.broker.retiring = True
        self.retire_deadline = time.monotonic() + RETIRE_NOW_TIMEOUT_SECONDS if now else None


def stop_user(
    registry,
    *,
    user: str,
    now: bool,
    handoff: Handoff,
    scheduler_user: str | None = None,
) -> dict[str, Any]:
    """Remove ``user`` from the pool and hand off or retire their scheduler.

    Returns the user's worker job IDs that the caller should cancel itself
    (only with ``now``), the user who received the scheduler, and whether the
    scheduler is retiring.
    """
    user = valid_user(user)
    owner = scheduler_user or getpass.getuser()
    handoff.broker.drain(user)
    job_ids: list[str] = []
    if now:
        shutdown = registry.request_worker_shutdown(user_name=user)
        job_ids = [str(job_id) for job_id in shutdown["job_ids"]]
    result: dict[str, Any] = {
        "user": user,
        "scheduler_user": owner,
        "job_ids": job_ids,
        # Queued workers from any user. The caller cancels only its own.
        "queued_job_ids": registry.queued_worker_jobs(),
        "handoff_user": None,
        "retiring": False,
    }
    if owner != user:
        return result
    if handoff.target is not None:
        result["handoff_user"] = handoff.target["user"]
        return result
    candidates = handoff.broker.ranked(exclude={user})
    if candidates:
        # Submitting through an agent can outlast the caller's request, so the
        # reply names the expected receiver and the handoff continues here.
        handoff.start_in_background(departing=user, now=now)
        result["handoff_user"] = candidates[0]
        return result
    if now:
        # Every remaining worker belongs to a user without a live agent, so
        # nobody else can cancel it. Workers exit at their next check-in.
        registry.request_worker_shutdown(all_users=True)
    handoff.retire(now=now)
    result["retiring"] = True
    return result


def scheduler_user() -> str:
    """Return the OS user that owns this scheduler process."""
    return os.environ.get("NRO_SCHEDULER_USER") or getpass.getuser()
