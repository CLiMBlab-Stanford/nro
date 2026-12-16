"""Slurm worker scripts and submission shared by derivatives and ingestion."""

import hashlib
import json
import shlex
from pathlib import Path

from nro.engine.execution import thread_environment
from nro.engine.io import atomic_write_text

from .execution_cache import cache_publication
from .registry import Registry
from .resources import GENERAL_RESOURCE_CLASS, GPU_RESOURCE_CLASS, LONG_CPU_RESOURCE_CLASS

DEFAULT_WORKER_IDLE_TIMEOUT = 30


@cache_publication
def _write_worker_script(
    registry: Registry,
    *,
    bids_root: Path,
    partition: str,
    account: str | None,
    hours: int,
    memory_gb: int,
    cpus: int,
    resource_class: str = GENERAL_RESOURCE_CLASS,
    idle_timeout: int = DEFAULT_WORKER_IDLE_TIMEOUT,
    drain_seconds: int = 15 * 60,
) -> Path:
    from nro.orchestration.scheduler_implementation import capture_worker_implementation

    # Workers run the binding's verified snapshot, so a checkout already moved
    # for a live install does not change what they run and must not stop them.
    source, site_path, python = capture_worker_implementation(
        registry.paths.control, bids_root, check_checkout=False
    )
    effective_idle_timeout = 0 if resource_class == GPU_RESOURCE_CLASS else idle_timeout
    profile_payload = json.dumps(
        {
            "bids_root": str(bids_root),
            "site_config": str(site_path),
            "source": source.digest,
            "python": str(python),
            "partition": partition,
            "account": account,
            "hours": hours,
            "cpus": cpus,
            # One run request prepares paired general and GPU scripts.  Keep
            # their profile common so either worker class can expand the other
            # after a dependency finishes.
            "idle_timeout": idle_timeout,
            "drain_seconds": drain_seconds,
        },
        sort_keys=True,
    )
    profile = hashlib.sha256(profile_payload.encode("utf-8")).hexdigest()[:12]
    path = registry.paths.workers / f"worker-{resource_class}-{memory_gb}gb-{profile}.sbatch"
    command = [
        str(python),
        "-m",
        "nro.orchestration.worker",
        "--bids-root",
        str(bids_root),
        "--resource-class",
        resource_class,
        "--memory-gb",
        str(memory_gb),
        "--idle-timeout",
        str(effective_idle_timeout),
        "--walltime-seconds",
        str(hours * 60 * 60),
        "--drain-seconds",
        str(drain_seconds),
        "--profile",
        profile,
    ]
    job_name = {
        GPU_RESOURCE_CLASS: "nro-gpu-worker",
        LONG_CPU_RESOURCE_CLASS: "nro-long-worker",
    }.get(resource_class, "nro-worker")
    lines = [
        "#!/usr/bin/env bash",
        f"#SBATCH --job-name={job_name}",
        f"#SBATCH --time={hours}:00:00",
        f"#SBATCH --mem={memory_gb}G",
        f"#SBATCH --cpus-per-task={cpus}",
        f"#SBATCH --output={registry.paths.workers}/slurm-%j.log",
    ]
    if partition:
        lines.append(f"#SBATCH --partition={partition}")
    if account:
        lines.append(f"#SBATCH --account={account}")
    if resource_class == GPU_RESOURCE_CLASS:
        lines.append("#SBATCH --gres=gpu:1")
    lines.extend(
        (
            "set -euo pipefail",
            "export NRO_PROCESS_ROLE=worker",
            f"export NRO_ALLOCATED_CPUS={cpus}",
            *(f"export {key}={value}" for key, value in thread_environment(cpus).items()),
            "exec " + shlex.join(source.command(command, site=site_path)),
        )
    )
    atomic_write_text(path, "\n".join(lines) + "\n")
    return path


@cache_publication
def _submit_workers(
    registry: Registry,
    request_id: str | None,
    script: Path,
    memory_gb: int,
    *,
    resource_class: str = GENERAL_RESOURCE_CLASS,
    minimum_memory_gb: int = 0,
) -> list[str]:
    from nro.orchestration.scheduler_implementation import validate_worker_script
    from nro.orchestration.submission_agents import AwaitingAgent, SubmissionRejected, submit

    validate_worker_script(registry.paths.control, script)
    submitted: list[str] = []
    awaiting = False
    registry.reconcile_scheduler_submissions()
    for submission_id, _token in registry.reserve_worker_submissions(
        request_id=request_id,
        resource_class=resource_class,
        memory_gb=memory_gb,
        minimum_memory_gb=minimum_memory_gb,
    ):
        try:
            job_id = submit(script)
            registry.update_submission(submission_id, state="submitted", slurm_job_id=job_id)
            submitted.append(job_id)
        except AwaitingAgent:
            # Release every reservation; the capacity lane retries them once
            # an agent joins.
            registry.update_submission(submission_id, state="error")
            if not awaiting:
                _retry_when_agent_joins(registry, script)
            awaiting = True
        except BaseException as error:
            registry.update_submission(submission_id, state="error")
            if isinstance(error, SubmissionRejected):
                raise RuntimeError(
                    f"Slurm rejected worker submission for {script}: {error}"
                ) from error
            raise
    return submitted


def _retry_when_agent_joins(registry: Registry, script: Path) -> None:
    """Queue a capacity request that the scheduler fulfills when an agent joins."""
    import time

    from nro.orchestration.scheduler_service import _queue_pool_expansion

    profile = script.stem.rsplit("-", 1)[-1] if script.stem.count("-") >= 3 else None
    _queue_pool_expansion(
        registry,
        {"profile": profile, "worker_id": "awaiting-agent", "sequence": time.time_ns()},
    )
