"""Run and launch one user's submission agent.

The agent is a small Slurm job. While a scheduler is active it polls for tasks,
runs ``sbatch`` or ``scancel`` as its user, and reports each result. It exits
after the scheduler has been gone for ``AGENT_IDLE_SECONDS``, when a newer agent
for the same user replaces it, or when its user cancels it. Shortly before its
wall-time limit it submits its own successor.

At most one agent runs per user. ``service/agents/<user>.json`` names the
current agent's Slurm job. A job that finds a different job named there exits.
"""

from __future__ import annotations

import argparse
import getpass
import os
import shlex
import signal
import socket
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from nro.engine.io import atomic_write_json, atomic_write_text, read_json
from nro.orchestration import slurm_jobs
from nro.orchestration.control_paths import ControlPaths
from nro.orchestration.local_processes import process_state
from nro.orchestration.submission_agents import (
    AGENT_POLL_SECONDS,
    SubmissionRejected,
    run_sbatch,
    run_scancel,
    valid_job_id,
    valid_user,
)

AGENT_IDLE_SECONDS = 60 * 60.0
AGENT_CPUS = 1
AGENT_MEMORY_GB = 2
# The agent submits its successor this long before its wall-time limit.
AGENT_RENEWAL_SECONDS = 15 * 60.0
_LOCK_STALE_SECONDS = 120.0


def agent_record_path(control: Path, user: str) -> Path:
    """Return the election record for one user's agent."""
    return ControlPaths(control).service_agents / f"{valid_user(user)}.json"


def read_agent(control: Path, user: str) -> dict[str, Any] | None:
    """Read one user's agent record, if present and well formed."""
    try:
        value = read_json(agent_record_path(control, user))
    except (FileNotFoundError, ValueError, OSError):
        return None
    if not isinstance(value, dict) or value.get("user") != user:
        return None
    return value


def _write_record(control: Path, record: dict[str, Any]) -> None:
    atomic_write_json(
        agent_record_path(control, record["user"]),
        record,
        sort_keys=True,
        mode=0o664,
        durable=True,
    )


def agent_alive(record: dict[str, Any] | None) -> bool:
    """Return whether the recorded agent job may still be queued or running."""
    if not record:
        return False
    job_id = str(record.get("job_id") or "")
    if not job_id:
        return False
    if job_id.startswith("local-"):
        if record.get("host") != socket.gethostname():
            return False
        try:
            return process_state(int(job_id.removeprefix("local-"))) != "absent"
        except ValueError:
            return False
    # An unknown Slurm state counts as alive so a flaky query cannot start a
    # second agent.
    return slurm_jobs.job_terminal(job_id) is not True


def write_agent_script(
    control: Path,
    *,
    user: str,
    source,
    site: Path,
    python: Path,
    partition: str,
    account: str | None,
    time_hours: int,
) -> Path:
    """Write the pinned Slurm script for one user's agent."""
    paths = ControlPaths(control)
    from nro.orchestration.registry import ensure_shared_directory

    ensure_shared_directory(paths.service_agents)
    script = paths.service_agents / f"agent-{valid_user(user)}.sbatch"
    command = source.command(
        (
            str(python),
            "-m",
            "nro.orchestration.submission_agent",
            "--walltime-seconds",
            str(int(time_hours) * 3600),
        ),
        site=site,
    )
    lines = [
        "#!/usr/bin/env bash",
        "#SBATCH --job-name=nro-agent",
        f"#SBATCH --time={int(time_hours)}:00:00",
        f"#SBATCH --mem={AGENT_MEMORY_GB}G",
        f"#SBATCH --cpus-per-task={AGENT_CPUS}",
        f"#SBATCH --output={paths.service_agents}/agent-{user}-%j.log",
    ]
    if partition:
        lines.append(f"#SBATCH --partition={partition}")
    if account:
        lines.append(f"#SBATCH --account={account}")
    lines.extend(("set -euo pipefail", "export NRO_PROCESS_ROLE=agent"))
    lines.append("exec " + shlex.join(command))
    atomic_write_text(script, "\n".join(lines) + "\n", mode=0o664)
    return script


class _UserLock:
    """Serialize agent launches by one user across processes and hosts."""

    def __init__(self, control: Path, user: str) -> None:
        self.path = ControlPaths(control).service_agents / f"{valid_user(user)}.lock"

    def __enter__(self) -> bool:
        deadline = time.monotonic() + 30.0
        while True:
            try:
                self.path.mkdir(mode=0o2775)
                return True
            except FileExistsError:
                try:
                    if time.time() - self.path.stat().st_mtime > _LOCK_STALE_SECONDS:
                        self.path.rmdir()
                        continue
                except OSError:
                    continue
                if time.monotonic() >= deadline:
                    return False
                time.sleep(0.2)

    def __exit__(self, *_exc) -> None:
        try:
            self.path.rmdir()
        except OSError:
            pass


def ensure_agent(
    control: Path,
    *,
    source,
    site: Path,
    python: Path,
    values: dict,
) -> str | None:
    """Start the calling user's agent unless one is already queued or running.

    Every ``nro run`` calls this, so running work always returns the user to the
    pool. Returns the agent's job ID, or ``None`` when Slurm is unavailable or
    the scheduler runs locally.
    """
    if os.environ.get("NRO_SCHEDULER_LOCAL") == "1" or not slurm_jobs.slurm_available():
        return None
    from nro.orchestration.registry import ensure_shared_directory
    from nro.orchestration.scheduler_bus import SCHEDULER_TIME_HOURS
    from nro.site.configuration import scheduler_partition

    user = getpass.getuser()
    ensure_shared_directory(ControlPaths(control).service_agents)
    record = read_agent(control, user)
    if agent_alive(record):
        return str(record["job_id"])
    with _UserLock(control, user) as locked:
        if not locked:
            return None
        record = read_agent(control, user)
        if agent_alive(record):
            return str(record["job_id"])
        script = write_agent_script(
            control,
            user=user,
            source=source,
            site=site,
            python=python,
            partition=scheduler_partition(values),
            account=values.get("account") or None,
            time_hours=int(values.get("scheduler_time") or SCHEDULER_TIME_HOURS),
        )
        job_id = run_sbatch(script)
        _write_record(
            control,
            {
                "user": user,
                "token": uuid.uuid4().hex,
                "job_id": job_id,
                "script": str(script),
                "host": socket.gethostname(),
                "created_at": time.time(),
            },
        )
        return job_id


def stop_agent(control: Path) -> str | None:
    """Cancel the calling user's agent and return its job ID, if one was live."""
    user = getpass.getuser()
    record = read_agent(control, user)
    if not agent_alive(record):
        return None
    job_id = str(record["job_id"])
    if job_id.startswith("local-"):
        try:
            os.kill(int(job_id.removeprefix("local-")), signal.SIGTERM)
        except (OSError, ValueError):
            pass
    else:
        run_scancel([job_id])
    record["job_id"] = ""
    _write_record(control, record)
    return job_id


def _inside_control(control: Path, script: str) -> Path:
    path = Path(script).resolve()
    root = Path(control).resolve()
    if root not in path.parents:
        raise SubmissionRejected(f"Refusing to submit a script outside the control store: {path}")
    if path.suffix != ".sbatch":
        raise SubmissionRejected(f"Refusing to submit a non-sbatch file: {path}")
    return path


def execute_task(control: Path, task: dict[str, Any]) -> dict[str, Any]:
    """Run one scheduler task as this user and return the result to report."""
    kind = task.get("kind")
    try:
        if kind == "sbatch":
            script = _inside_control(control, str(task["script"]))
            dependency = task.get("dependency")
            return {"job_id": run_sbatch(script, dependency=dependency)}
        if kind == "scancel":
            ids = [valid_job_id(job_id) for job_id in task.get("job_ids", ())]
            return {"errors": run_scancel(ids, pending_only=bool(task.get("pending_only")))}
    except (SubmissionRejected, ValueError, OSError) as error:
        return {"error": str(error)}
    return {"error": f"Unknown agent task kind: {kind!r}"}


def _call(active: dict, payload: dict) -> Any:
    from nro.orchestration.scheduler_bus import create_message
    from nro.orchestration.scheduler_client import _response_result
    from nro.orchestration.scheduler_rpc import request

    response = request(active, create_message(payload), timeout=30.0, durable=False)
    return _response_result(response)


def serve(control: Path, *, walltime_seconds: float) -> int:
    """Poll the active scheduler for tasks until this agent should exit."""
    from nro.orchestration.scheduler_bus import read_active

    user = getpass.getuser()
    job_id = os.environ.get("SLURM_JOB_ID") or f"local-{os.getpid()}"
    started = time.monotonic()
    stopping = False

    def request_stop(_signum, _frame) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    idle_since: float | None = None
    renewed = False
    while not stopping:
        record = read_agent(control, user)
        if record is None or str(record.get("job_id")) != job_id:
            print(f"Agent {job_id} was replaced; exiting", flush=True)
            return 0
        active = read_active(control)
        now = time.monotonic()
        if active is None or active.get("reloading"):
            idle_since = idle_since or now
            if now - idle_since >= AGENT_IDLE_SECONDS:
                print("No scheduler has been active for an hour; exiting", flush=True)
                break
            time.sleep(5.0)
            continue
        idle_since = None
        if (
            not renewed
            and walltime_seconds
            and now - started >= walltime_seconds - AGENT_RENEWAL_SECONDS
            and record.get("script")
        ):
            try:
                successor = run_sbatch(_inside_control(control, str(record["script"])))
            except SubmissionRejected as error:
                print(f"WARNING: could not submit successor agent: {error}", flush=True)
            else:
                record["job_id"] = successor
                _write_record(control, record)
                print(f"Submitted successor agent {successor}; exiting", flush=True)
                return 0
            renewed = True
        token = str(record["token"])
        try:
            reply = _call(
                active,
                {
                    "operation": "agent",
                    "action": "poll",
                    "user": user,
                    "token": token,
                    "job_id": job_id,
                },
            )
        except Exception as error:  # noqa: BLE001 - keep polling across scheduler restarts
            print(f"WARNING: agent poll failed: {type(error).__name__}: {error}", flush=True)
            time.sleep(5.0)
            continue
        for task in reply.get("tasks", ()):
            result = execute_task(control, task)
            try:
                _call(
                    active,
                    {
                        "operation": "agent",
                        "action": "report",
                        "user": user,
                        "token": token,
                        "task_id": str(task["id"]),
                        "result": result,
                    },
                )
            except Exception as error:  # noqa: BLE001
                print(f"WARNING: agent report failed: {type(error).__name__}: {error}", flush=True)
        time.sleep(float(reply.get("interval") or AGENT_POLL_SECONDS))
    record = read_agent(control, user)
    if record is not None and str(record.get("job_id")) == job_id:
        record["job_id"] = ""
        _write_record(control, record)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the agent process for the configured control store."""
    parser = argparse.ArgumentParser(prog="nro.orchestration.submission_agent")
    parser.add_argument("--walltime-seconds", type=float, default=0.0)
    args = parser.parse_args(argv)
    from nro.site.configuration import settings

    values = settings()[0]
    return serve(Path(values["registry"]), walltime_seconds=args.walltime_seconds)


if __name__ == "__main__":
    sys.exit(main())
