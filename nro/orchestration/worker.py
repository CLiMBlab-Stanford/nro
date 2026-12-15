"""Reusable foreground worker for the nro derivative registry."""

from __future__ import annotations

import argparse
import faulthandler
import hashlib
import json
import os
import random
import signal
import subprocess
import sys
import time
import traceback
import uuid
from collections import deque
from pathlib import Path

import yaml

from nro.engine.references import resolve_public_payload
from nro.orchestration.attempt_files import AttemptFiles, record_step
from nro.orchestration.completion import record_completion
from nro.orchestration.contracts import ExecutionEnvelope, subject_label
from nro.orchestration.control_paths import ControlPaths
from nro.orchestration.dependency_state import AttemptInvalidated
from nro.orchestration.execution import (
    ExecutionLauncher,
    ShutdownUnconfirmed,
    SubprocessExecutionLauncher,
)
from nro.orchestration.execution_cache import cleanup_cache
from nro.orchestration.registry import (
    Registry,
    RegistryLockTimeout,
    ensure_shared_directory,
    utcnow,
)
from nro.orchestration.resource_handoff import RESOURCE_HANDOFF_EXIT
from nro.orchestration.resources import WORKER_COMPATIBILITY
from nro.orchestration.scheduler_client import SchedulerError
from nro.orchestration.scheduler_implementation import validate_worker_script
from nro.orchestration.service_relief import await_service_relief
from nro.orchestration.sql_values import JSON_VALUES, json_values
from nro.orchestration.worker_protocol import WorkerUpgradeRequired
from nro.site.paths import bids_path

COMPATIBLE = WORKER_COMPATIBILITY
RUNNING_CHECKIN_INTERVAL = 10.0


def _append_event(work_item: ExecutionEnvelope, event: dict) -> None:
    path = work_item.log_path.parent / "events.jsonl"
    ensure_shared_directory(path.parent)
    record = {
        "timestamp": utcnow(),
        "work_item_id": work_item.work_item_id,
        **event,
    }
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    try:
        path.chmod(0o664)
    except PermissionError:
        pass


def _update_orchestration_step(
    log_path: Path,
    *,
    status: str,
    started_at: float,
    error: str | None = None,
) -> None:
    """Track coordinator-owned completion validation in the shared step ledger."""
    path = AttemptFiles.for_log(log_path).current_steps
    ensure_shared_directory(path.parent)
    record_step(
        path,
        {
            "step_id": "orchestration:completion",
            "name": "Completion Validation and Provenance",
            "status": status,
            "timestamp": utcnow(),
            "outputs": [],
            "command": None,
            "cwd": os.getcwd(),
            "reason": "Validate and fingerprint work-item outputs after module completion.",
            "elapsed_seconds": time.monotonic() - started_at,
            "error": error,
        },
        durable=True,
    )


def _outputs(work_item: ExecutionEnvelope) -> tuple[Path, ...]:
    """Resolve public work-item outputs from the immutable module DAG ledger.

    Workers must never discover derivatives by walking an output directory:
    stale or unrelated files would then become part of the work-item contract.
    Variable-cardinality directory nodes expose one fixed manifest, whose
    public inventory is expanded here for work-item-level missing-file detection.
    """
    root = work_item.output_root
    declared = work_item.expected_outputs
    if not declared:
        raise RuntimeError(
            f"Work item has an empty fixed output contract: {work_item.work_item_id}"
        )
    resolved_root = root.resolve()
    values: set[Path] = set()
    for candidate in declared:
        resolved = candidate.expanduser().resolve()
        try:
            resolved.relative_to(resolved_root)
        except ValueError as error:
            raise RuntimeError(
                f"Work-item output contract escapes its derivative root: {resolved}"
            ) from error
        if not resolved.is_file() or resolved.stat().st_size <= 0:
            raise RuntimeError(f"Work item did not produce nonempty declared output: {resolved}")
        values.add(resolved)

    missing_references: set[Path] = set()

    def referenced(value, *, base: Path) -> None:
        if isinstance(value, dict):
            for item in value.values():
                referenced(item, base=base)
        elif isinstance(value, (list, tuple)):
            for item in value:
                referenced(item, base=base)
        elif isinstance(value, str) and value.strip():
            candidate = Path(value).expanduser()
            if not candidate.is_absolute():
                candidate = base / candidate
            resolved = candidate.resolve()
            try:
                resolved.relative_to(resolved_root)
            except ValueError:
                return
            if resolved.is_file() and resolved.stat().st_size > 0:
                values.add(resolved)
            else:
                missing_references.add(resolved)

    pending = [
        path
        for path in values
        if path.name.endswith(("_manifest.json", "_manifest.yaml", "_manifest.yml"))
    ]
    visited: set[Path] = set()
    while pending:
        manifest_path = pending.pop()
        if manifest_path in visited:
            continue
        visited.add(manifest_path)
        try:
            if manifest_path.suffix == ".json":
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            else:
                manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, yaml.YAMLError, TypeError) as error:
            raise RuntimeError(
                f"Work-item publication manifest is unreadable: {manifest_path}: {error}"
            ) from error
        if not isinstance(manifest, dict):
            raise RuntimeError(f"Work-item publication manifest is not a mapping: {manifest_path}")
        manifest = resolve_public_payload(manifest_path, manifest)
        before = set(values)
        inventory = manifest.get("public_outputs")
        if inventory is None:
            inventory = manifest.get("outputs", {})
        referenced(inventory, base=manifest_path.parent)
        pending.extend(
            path
            for path in values - before
            if path.name.endswith(("_manifest.json", "_manifest.yaml", "_manifest.yml"))
        )
    if missing_references:
        raise RuntimeError(
            "Work-item publication inventory contains missing or empty output(s): "
            + ", ".join(str(path) for path in sorted(missing_references))
        )
    return tuple(sorted(values))


def _failure_summary(log_path: Path, return_code: int) -> str:
    try:
        with log_path.open(encoding="utf-8", errors="replace") as stream:
            tail = deque(stream, maxlen=500)
    except OSError:
        tail = ()
    failed_step = None
    error = None
    for line in tail:
        if "Failed Step:" in line:
            failed_step = line.split("Failed Step:", 1)[1].strip()
        if "Error:" in line:
            error = line.split("Error:", 1)[1].strip()
        elif "FATAL:" in line:
            error = line.split("FATAL:", 1)[1].strip()
    details = []
    if failed_step:
        details.append(f"failed step {failed_step}")
    if error:
        details.append(error)
    suffix = "; ".join(details) if details else f"see {log_path}"
    return f"Derivative command exited with status {return_code}: {suffix}"


def _runner_graph_signature(registry: Registry, work_item_id: int) -> str:
    """Fingerprint the artifact topology and transitive BIDS state.

    Source mtimes and sizes distinguish a genuinely new BIDS data state at an
    existing pathname. Commands and source code are execution details rather
    than evidence that the derivative contract changed.
    """
    if hasattr(registry, "runner_graph_signature"):
        return registry.runner_graph_signature(work_item_id)
    with registry.connection() as db:
        closure = [
            dict(row)
            for row in db.execute(
                """
                WITH RECURSIVE ancestors(id) AS (
                    SELECT ?
                    UNION
                    SELECT dependency.upstream_work_item_id
                    FROM work_item_dependencies dependency
                    JOIN ancestors ON dependency.work_item_id=ancestors.id
                )
                SELECT work_item.id, work_item.work_item_key,
                       work_item.artifact_fingerprint, payload.input_paths_json
                FROM work_items work_item JOIN ancestors ON ancestors.id=work_item.id
                JOIN work_item_payloads payload ON payload.work_item_id=work_item.id
                ORDER BY work_item.work_item_key
                """,
                (work_item_id,),
            )
        ]
        closure_ids = {int(row["id"]) for row in closure}
        keys_by_id = {int(row["id"]): str(row["work_item_key"]) for row in closure}
        closure_values = json_values(sorted(closure_ids))
        edges = sorted(
            (keys_by_id[int(row["work_item_id"])], keys_by_id[int(row["upstream_work_item_id"])])
            for row in db.execute(
                f"""SELECT work_item_id, upstream_work_item_id FROM work_item_dependencies
                    WHERE work_item_id IN ({JSON_VALUES})
                      AND upstream_work_item_id IN ({JSON_VALUES})""",
                (closure_values, closure_values),
            )
        )
    root = next(row for row in closure if int(row["id"]) == work_item_id)
    source_paths = sorted(
        {
            str(Path(value).expanduser().resolve())
            for row in closure
            for value in json.loads(str(row["input_paths_json"]))
        }
    )
    source_state = []
    for value in source_paths:
        path = Path(value)
        try:
            stat = path.stat()
            source_state.append(
                {"path": value, "size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}
            )
        except OSError:
            source_state.append({"path": value, "missing": True})
    payload = {
        "artifact_fingerprint": root["artifact_fingerprint"],
        "work_items": [
            {
                "work_item_key": str(row["work_item_key"]),
                "artifact_fingerprint": str(row["artifact_fingerprint"]),
            }
            for row in closure
        ],
        "edges": edges,
        "source_state": source_state,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _looks_like_oom(log_path: Path, return_code: int) -> bool:
    if return_code in {-9, 137}:
        return True
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")[-200_000:].lower()
    except OSError:
        return False
    if "cuda out of memory" in text or "torch.outofmemoryerror" in text:
        return False
    nested_host_oom = any(
        marker in text
        for marker in (
            "command failed (137)",
            "return code: 137",
            "exit code: 137",
        )
    )
    if nested_host_oom:
        return True
    return any(
        marker in text for marker in ("out of memory", "out_of_memory", "oom_kill", "oom-kill")
    )


class Worker:
    """Claim derivative work items or ingestion stages and supervise execution."""

    def __init__(
        self,
        registry: Registry,
        *,
        resource_class: str,
        memory_gb: int = 32,
        idle_timeout: float = 30.0,
        poll_interval: float = 5.0,
        walltime_seconds: float | None = None,
        drain_seconds: float = 15 * 60,
        profile: str | None = None,
        launcher: ExecutionLauncher | None = None,
        worker_id: str | None = None,
    ) -> None:
        """Configure registry access, resource limits, polling, and the execution launcher."""
        self.registry = registry
        self.resource_class = resource_class
        self.memory_gb = memory_gb
        self.idle_timeout = idle_timeout
        # The state this worker last reported for an attempt, used for the
        # release log line so that it needs no scheduler round trip.
        self._reported_attempt: tuple[int, str, str | None] | None = None
        self.poll_interval = poll_interval
        self.deadline = (
            time.monotonic() + walltime_seconds if walltime_seconds is not None else None
        )
        self.drain_seconds = drain_seconds
        self.profile = profile
        self.worker_id = worker_id or (
            f"{os.environ.get('SLURM_JOB_ID', 'local')}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        )
        self.launcher = launcher or SubprocessExecutionLauncher()
        self.stop_requested = False
        self.service_relief: str | None = None
        # Set when the scheduler answers a claim with ``upgrade``.
        self.upgrade_requested = False

    def _retire_for_service(self) -> bool:
        """Retire this allocation when a control service is waiting for Slurm."""
        service = await_service_relief(
            self.registry.paths.control,
            worker_id=self.worker_id,
            poll_seconds=self.poll_interval,
        )
        if service is None:
            return False
        self.service_relief = service.name
        self._log(
            f"retiring idle allocation for pending {service.name} job {service.job_id} "
            f"({service.reason})"
        )
        return True

    def _allocation_timed_out(self, return_code: int) -> bool:
        """Identify a command stopped by the worker allocation deadline.

        Slurm signals the command and this worker together. The command may
        trap SIGTERM and exit with another nonzero status, so a signal received
        by the worker also identifies the interruption.
        """
        if return_code == 0 or self.deadline is None:
            return False
        if return_code != -signal.SIGTERM and not self.stop_requested:
            return False
        # The deadline starts a few seconds after the Slurm allocation. Allow
        # for that skew and for one launcher polling interval.
        tolerance = max(60.0, self.poll_interval * 2)
        return time.monotonic() >= self.deadline - tolerance

    def _log(self, message: str) -> None:
        """Write a concise lifecycle record to the Slurm worker stream."""
        print(f"{utcnow()} nro worker {self.worker_id}: {message}", flush=True)

    def _attempt_summary(self, attempt_id: int) -> str:
        reported = self._reported_attempt
        if reported is not None and reported[0] == attempt_id:
            summary = f"attempt state={reported[1]}"
            if reported[2]:
                summary += f"; error={reported[2]}"
            return summary
        if hasattr(self.registry, "attempt_summary"):
            return self.registry.attempt_summary(attempt_id)
        with self.registry.connection() as db:
            row = db.execute(
                "SELECT state, error_message FROM attempts WHERE id=?", (attempt_id,)
            ).fetchone()
        if row is None:
            return "attempt record missing"
        summary = f"attempt state={row['state']}"
        if row["error_message"]:
            summary += f"; error={row['error_message']}"
        return summary

    def _submit_successor(self) -> None:
        job_id = os.environ.get("SLURM_JOB_ID")
        if not job_id:
            return
        if hasattr(self.registry, "request_capacity"):
            self.registry.request_capacity(
                "successor",
                resource_class=self.resource_class,
                memory_gb=self.memory_gb,
                profile=self.profile,
            )
            return
        script = self.registry.paths.workers / f"worker-{self.resource_class}.sbatch"
        tier_name = f"worker-{self.resource_class}-{self.memory_gb}gb"
        if self.profile:
            tier_name += f"-{self.profile}"
        tier_script = self.registry.paths.workers / f"{tier_name}.sbatch"
        if tier_script.is_file():
            script = tier_script
        if not script.is_file():
            return
        reservation = self.registry.reserve_worker_successor(
            worker_id=self.worker_id,
            resource_class=self.resource_class,
            memory_gb=self.memory_gb,
        )
        if reservation is None:
            return
        submission_id, _token = reservation
        try:
            validate_worker_script(self.registry.paths.control, script)
            result = subprocess.run(
                ["sbatch", "--parsable", f"--dependency=afterany:{job_id}", str(script)],
                check=True,
                text=True,
                capture_output=True,
            )
            successor_id = result.stdout.strip().split(";", 1)[0]
            if not successor_id:
                raise RuntimeError(f"sbatch returned no successor job ID: {result.stdout!r}")
            self.registry.update_submission(
                submission_id, state="submitted", slurm_job_id=successor_id
            )
        except BaseException as error:
            self.registry.update_submission(submission_id, state="error")
            print(f"WARNING: could not submit replacement worker: {error}", file=sys.stderr)

    def _submit_adaptive_worker(self, memory_gb: int) -> None:
        if not os.environ.get("SLURM_JOB_ID"):
            return
        if hasattr(self.registry, "request_capacity"):
            self.registry.request_capacity(
                "adaptive",
                resource_class=self.resource_class,
                memory_gb=memory_gb,
                profile=self.profile,
            )
            return
        profile_suffix = f"-{self.profile}" if self.profile else ""
        script = self.registry.paths.workers / (
            f"worker-{self.resource_class}-{memory_gb}gb{profile_suffix}.sbatch"
        )
        if not script.is_file():
            candidates: list[tuple[int, Path]] = []
            prefix = f"worker-{self.resource_class}-"
            pattern = (
                f"{prefix}*gb-{self.profile}.sbatch" if self.profile else f"{prefix}*gb.sbatch"
            )
            for candidate in self.registry.paths.workers.glob(pattern):
                value = candidate.name.removeprefix(prefix)
                value = value.removesuffix(
                    f"gb-{self.profile}.sbatch" if self.profile else "gb.sbatch"
                )
                if value.isdigit() and int(value) >= memory_gb:
                    candidates.append((int(value), candidate))
            if not candidates:
                print(
                    f"WARNING: no worker script can satisfy a {memory_gb} GB OOM retry",
                    file=sys.stderr,
                )
                return
            memory_gb, script = min(candidates)
        reservation = self.registry.reserve_adaptive_worker(
            resource_class=self.resource_class,
            memory_gb=memory_gb,
        )
        if reservation is None:
            return
        submission_id, _token = reservation
        try:
            validate_worker_script(self.registry.paths.control, script)
            result = subprocess.run(
                ["sbatch", "--parsable", str(script)],
                check=True,
                text=True,
                capture_output=True,
            )
            job_id = result.stdout.strip().split(";", 1)[0]
            if not job_id:
                raise RuntimeError(f"sbatch returned no adaptive worker job ID: {result.stdout!r}")
            self.registry.update_submission(submission_id, state="submitted", slurm_job_id=job_id)
        except BaseException as error:
            self.registry.update_submission(submission_id, state="error")
            print(f"WARNING: could not submit {memory_gb} GB worker: {error}", file=sys.stderr)

    def _expand_ready_pool(self) -> None:
        """Add ordinary workers when a completed dependency exposes parallel work."""
        if not os.environ.get("SLURM_JOB_ID"):
            return
        if hasattr(self.registry, "request_capacity"):
            self.registry.request_capacity(
                "expand",
                resource_class=self.resource_class,
                # Pool expansion supplies the least expensive worker that can
                # claim newly ready work. The completing worker may itself be
                # an OOM retry and must not propagate its elevated tier.
                memory_gb=1,
                profile=self.profile,
            )
            return
        profile_suffix = f"-{self.profile}" if self.profile else ""
        prefix = f"worker-{self.resource_class}-"
        suffix = f"gb{profile_suffix}.sbatch"
        tiers: list[tuple[int, Path]] = []
        for candidate in self.registry.paths.workers.glob(f"{prefix}*{suffix}"):
            value = candidate.name.removeprefix(prefix).removesuffix(suffix)
            if value.isdigit():
                tiers.append((int(value), candidate))
        if not tiers:
            print(
                f"WARNING: cannot expand worker pool; no {self.resource_class} scripts exist",
                file=sys.stderr,
            )
            return
        reservations: list[tuple[int, str]] = []
        script = tiers[0][1]
        lower_memory = 0
        for memory_gb, candidate in sorted(tiers):
            reservations = self.registry.reserve_worker_submissions(
                request_id=None,
                resource_class=self.resource_class,
                memory_gb=memory_gb,
                minimum_memory_gb=lower_memory,
            )
            lower_memory = memory_gb
            if reservations:
                script = candidate
                break
        for submission_id, _token in reservations:
            try:
                validate_worker_script(self.registry.paths.control, script)
                result = subprocess.run(
                    ["sbatch", "--parsable", str(script)],
                    check=True,
                    text=True,
                    capture_output=True,
                )
                job_id = result.stdout.strip().split(";", 1)[0]
                if not job_id:
                    raise RuntimeError(
                        f"sbatch returned no expansion worker job ID: {result.stdout!r}"
                    )
                self.registry.update_submission(
                    submission_id, state="submitted", slurm_job_id=job_id
                )
            except BaseException as error:
                self.registry.update_submission(submission_id, state="error")
                print(f"WARNING: could not expand worker pool: {error}", file=sys.stderr)

    def _signal(self, signum, _frame) -> None:
        self.stop_requested = True
        self.launcher.terminate()

    def _execute(self, work_item: ExecutionEnvelope) -> None:
        attempt_id = work_item.attempt_id
        command = work_item.execution.command
        log_path = work_item.log_path
        ensure_shared_directory(log_path.parent)
        attempt_files = AttemptFiles.for_log(log_path)
        step_ledger = attempt_files.current_steps
        handoff_path = log_path.parent / f"resource-handoff-{attempt_id}.json"
        handoff_path.unlink(missing_ok=True)
        resource_task_id = work_item.resource_task_id

        def finish(
            state: str,
            *,
            error_type: str | None = None,
            error_message: str | None = None,
        ) -> None:
            self._reported_attempt = (attempt_id, state, error_message)
            if resource_task_id is None:
                self.registry.finish_attempt(
                    attempt_id,
                    state=state,
                    error_type=error_type,
                    error_message=error_message,
                )
            else:
                self.registry.finish_resource_step(
                    resource_task_id,
                    attempt_id,
                    state=state,
                    error_type=error_type,
                    error_message=error_message,
                )

        # These files describe one current attempt, just like the stored work-item.log. Do
        # not let obsolete branch-specific nodes from an older attempt leak
        # into the new database completion record's private-artifact inventory.
        for current_attempt_file in (
            step_ledger,
            attempt_files.step_events,
            attempt_files.runner_graph,
        ):
            current_attempt_file.unlink(missing_ok=True)
        cancelled = False
        scheduler_cancelled = False
        completion_started: float | None = None
        started_runner_graph_signature = _runner_graph_signature(
            self.registry, work_item.work_item_id
        )
        _append_event(
            work_item,
            {
                "event": "attempt_started",
                "attempt_id": attempt_id,
                "worker_id": self.worker_id,
                "command": command,
                "cwd": os.getcwd(),
                "log": str(log_path),
                "inputs": [str(path) for path in work_item.input_paths],
                "runtime_config": str(work_item.execution.runtime_config),
                "revision_fingerprint": work_item.revision_fingerprint,
                "runner_graph_signature": started_runner_graph_signature,
            },
        )
        try:
            with log_path.open("w", encoding="utf-8") as log:
                try:
                    log_path.chmod(0o664)
                except PermissionError:
                    pass
                log.write(f"{utcnow()} nro worker {self.worker_id}\n")
                log.write(f"Command: {json.dumps(command)}\n")
                log.flush()
                if not str(work_item.execution.runtime_config).strip():
                    log.write(
                        "FATAL: Work item has no registry-pinned runtime configuration; "
                        "re-plan it with python -m nro.bin.run\n"
                    )
                    log.flush()
                    raise RuntimeError(
                        "Work item has no registry-pinned runtime configuration; "
                        "re-plan it with python -m nro.bin.run"
                    )

                next_checkin = 0.0
                checkin_state = (False, False)

                def checkin() -> tuple[bool, bool]:
                    nonlocal next_checkin, checkin_state
                    if self.stop_requested:
                        return True, False
                    now = time.monotonic()
                    if now < next_checkin:
                        return checkin_state
                    try:
                        if hasattr(self.registry, "worker_checkin"):
                            state = self.registry.worker_checkin(
                                self.worker_id,
                                state="running",
                                attempt_id=attempt_id,
                            )
                            scheduler_cancelled = bool(state.get("attempt_cancel_requested"))
                            shutdown_requested = bool(state.get("shutdown_requested"))
                        else:
                            self.registry.heartbeat_worker(self.worker_id, state="running")
                            scheduler_cancelled = self.registry.attempt_cancel_requested(attempt_id)
                            shutdown_requested = False
                    except SchedulerError as error:
                        if error.error_type is not None:
                            raise
                        next_checkin = now + RUNNING_CHECKIN_INTERVAL
                        log.write(
                            f"{utcnow()} WARNING: Scheduler check-in delayed; "
                            f"the running command will continue: {error}\n"
                        )
                        log.flush()
                        return checkin_state
                    checkin_state = (
                        shutdown_requested or scheduler_cancelled,
                        scheduler_cancelled,
                    )
                    next_checkin = now + RUNNING_CHECKIN_INTERVAL * random.uniform(0.8, 1.2)
                    return checkin_state

                def cancellation_state() -> tuple[bool, bool]:
                    return checkin()

                self.registry.record_attempt_process(attempt_id, -1)

                def heartbeat() -> None:
                    checkin()

                result = self.launcher.run(
                    work_item,
                    stdout=log,
                    environment={
                        # The attempt's own level replaces any inherited one.
                        **{
                            name: value
                            for name, value in os.environ.items()
                            if name != "NRO_RETENTION_LEVEL"
                        },
                        "NRO_WORK_ITEM_ID": str(work_item.work_item_id),
                        "NRO_ATTEMPT_ID": str(attempt_id),
                        "NRO_STEP_LEDGER": str(step_ledger),
                        "NRO_WORKER_MEMORY_GB": str(self.memory_gb),
                        "NRO_RUNTIME_CONFIG": str(work_item.execution.runtime_config),
                        "NRO_CONFIGURATION_FINGERPRINT": work_item.config_fingerprint,
                        "NRO_RUNNER_GRAPH_SIGNATURE": started_runner_graph_signature,
                        "NRO_WORKER_RESOURCE_CLASS": self.resource_class,
                        "NRO_RESOURCE_HANDOFF": str(handoff_path),
                        "NRO_COMPLETED_RESOURCE_STEPS": json.dumps(
                            work_item.completed_resource_steps
                        ),
                        **(
                            {"NRO_TARGET_STEP_ID": work_item.target_step_id}
                            if work_item.target_step_id is not None
                            else {}
                        ),
                        **(
                            {"NRO_RETENTION_LEVEL": str(work_item.retention_level)}
                            if work_item.retention_level is not None
                            else {}
                        ),
                        **(
                            {
                                "NRO_SOURCE_MARKUP": json.dumps(
                                    work_item.work_item_contract["processing"]["source_markup"],
                                    sort_keys=True,
                                )
                            }
                            if "source_markup" in work_item.work_item_contract.get("processing", {})
                            else {}
                        ),
                    },
                    poll_interval=self.poll_interval,
                    cancellation_state=cancellation_state,
                    heartbeat=heartbeat,
                    process_started=lambda group: self.registry.record_attempt_process(
                        attempt_id, group
                    ),
                )
                if self._retire_for_service():
                    return
                cancelled = result.cancelled
                scheduler_cancelled = result.scheduler_cancelled
                return_code = result.return_code
            if return_code == RESOURCE_HANDOFF_EXIT:
                try:
                    handoff = json.loads(handoff_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as error:
                    raise RuntimeError(
                        "Runner requested a resource handoff without a readable request"
                    ) from error
                kind = handoff.get("kind")
                if kind == "execute_step" and resource_task_id is None:
                    self.registry.defer_resource_step(
                        attempt_id,
                        step_id=str(handoff["step_id"]),
                        resource_class=str(handoff["resource_class"]),
                        memory_gb=32,
                    )
                    _append_event(
                        work_item,
                        {
                            "event": "attempt_resource_handoff",
                            "attempt_id": attempt_id,
                            "step_id": handoff["step_id"],
                            "resource_class": handoff["resource_class"],
                        },
                    )
                    return
                if kind == "resume_parent" and resource_task_id is not None:
                    finish(
                        "cancelled",
                        error_type="ResourcePreconditionChanged",
                        error_message=str(handoff.get("reason") or "Step inputs changed"),
                    )
                    return
                raise RuntimeError(f"Invalid runner resource handoff: {handoff!r}")
            if not scheduler_cancelled and self._allocation_timed_out(return_code):
                message = (
                    "Worker allocation reached its Slurm wall-time limit; "
                    "the work item was returned to the ready queue"
                )
                self.registry.interrupt_attempt_for_worker_expiry(
                    attempt_id,
                    error_message=message,
                )
                _append_event(
                    work_item,
                    {
                        "event": "worker_allocation_expired",
                        "attempt_id": attempt_id,
                        "return_code": return_code,
                        "error": message,
                    },
                )
                return
            if self.stop_requested and return_code != 0:
                # The worker was signalled while the command ran. The command can
                # exit before the next cancellation poll observes that signal.
                cancelled = True
            if cancelled:
                # Registry-issued cancellations already carry their durable
                # cause.  A worker-level signal is infrastructure interruption
                # and is safe to resume under existing demand.
                finish(
                    state="cancelled",
                    error_type=None if scheduler_cancelled else "WorkerTerminated",
                    error_message=None
                    if scheduler_cancelled
                    else "Worker terminated while a work item was running",
                )
                _append_event(
                    work_item,
                    {"event": "attempt_cancelled", "attempt_id": attempt_id},
                )
                return
            if return_code != 0:
                message = _failure_summary(log_path, return_code)
                if _looks_like_oom(log_path, return_code):
                    if resource_task_id is not None:
                        finish("error", error_type="OutOfMemory", error_message=message)
                        next_memory = None
                    else:
                        next_memory = self.registry.record_oom(attempt_id, message=message)
                    self._cancel_failed_descendants(work_item)
                    _append_event(
                        work_item,
                        {
                            "event": "attempt_oom",
                            "attempt_id": attempt_id,
                            "memory_gb": self.memory_gb,
                            "retry_memory_gb": next_memory,
                            "error": message,
                        },
                    )
                    if next_memory is not None:
                        self._submit_adaptive_worker(next_memory)
                    return
                finish(
                    state="error",
                    error_type="CalledProcessError",
                    error_message=message,
                )
                self._cancel_failed_descendants(work_item)
                _append_event(
                    work_item,
                    {
                        "event": "attempt_failed",
                        "attempt_id": attempt_id,
                        "return_code": return_code,
                        "error": message,
                    },
                )
                return
            current_runner_graph_signature = _runner_graph_signature(
                self.registry, work_item.work_item_id
            )
            if current_runner_graph_signature != started_runner_graph_signature:
                message = (
                    "BIDS/workflow work-item DAG changed while the attempt was running; "
                    "discarding this completion and returning the work item to the ready queue"
                )
                finish(
                    state="cancelled",
                    error_type="WorkItemGraphChanged",
                    error_message=message,
                )
                _append_event(
                    work_item,
                    {
                        "event": "attempt_graph_changed",
                        "attempt_id": attempt_id,
                        "error": message,
                    },
                )
                return
            if resource_task_id is not None:
                finish("success")
                _append_event(
                    work_item,
                    {
                        "event": "resource_step_succeeded",
                        "attempt_id": attempt_id,
                        "resource_task_id": resource_task_id,
                        "step_id": work_item.target_step_id,
                    },
                )
                return
            completion_started = time.monotonic()
            _update_orchestration_step(
                log_path,
                status="running",
                started_at=completion_started,
            )
            outputs = _outputs(work_item)
            manifest = (
                self.registry.record_completion(
                    work_item_id=work_item.work_item_id,
                    attempt_id=attempt_id,
                    outputs=outputs,
                )
                if hasattr(self.registry, "record_completion")
                else record_completion(
                    self.registry,
                    work_item_id=work_item.work_item_id,
                    attempt_id=attempt_id,
                    outputs=outputs,
                )
            )
            _update_orchestration_step(
                log_path,
                status="success",
                started_at=completion_started,
            )
            completion_started = None
            finish("success")
            _append_event(
                work_item,
                {
                    "event": "attempt_succeeded",
                    "attempt_id": attempt_id,
                    "generation": manifest["generation"],
                    "outputs": [item["path"] for item in manifest["public_outputs"]],
                },
            )
        except ShutdownUnconfirmed as error:
            self.stop_requested = True
            self._log(str(error) + "; retaining the active attempt until shutdown is confirmed")
        except AttemptInvalidated as error:
            finish("cancelled", error_type="UpstreamStale", error_message=str(error))
            _append_event(
                work_item,
                {"event": "attempt_cancelled", "attempt_id": attempt_id, "error": str(error)},
            )
        except RegistryLockTimeout as error:
            message = f"Registry temporarily unavailable: {error}"
            finish(
                state="cancelled",
                error_type="RegistryUnavailable",
                error_message=message,
            )
            _append_event(
                work_item,
                {"event": "attempt_cancelled", "attempt_id": attempt_id, "error": message},
            )
        except BaseException as error:
            message = f"{type(error).__name__}: {error}"
            if completion_started is not None:
                try:
                    _update_orchestration_step(
                        log_path,
                        status="error",
                        started_at=completion_started,
                        error=message,
                    )
                except BaseException:
                    pass
            finish("error", error_type=type(error).__name__, error_message=message)
            self._cancel_failed_descendants(work_item)
            _append_event(
                work_item,
                {
                    "event": "attempt_failed",
                    "attempt_id": attempt_id,
                    "error": message,
                    "traceback": traceback.format_exc(),
                },
            )
        finally:
            handoff_path.unlink(missing_ok=True)

    def _execute_ingestion(self, record: dict) -> None:
        """Supervise a noninteractive ingestion stage without derivative completion checks."""
        from types import SimpleNamespace

        from nro.bidsify.store import IngestionStore
        from nro.orchestration.contracts import ExecutionRecipe

        branch = record.get("branch", "main")
        store = None
        log_path: Path | None = None
        try:
            if hasattr(self.registry, "finish_ingestion"):
                control = ControlPaths(self.registry.paths.control)
                root = (
                    control.ingestion if branch == "main" else control.branch(branch) / "ingestion"
                )
            else:
                store = IngestionStore(self.registry, branch=branch)
                root = store.root
            log_path = root / f"{record['id']}.log"
            result_path = root / f"{record['id']}.result"
            result_path.unlink(missing_ok=True)
            envelope = SimpleNamespace(
                execution=ExecutionRecipe(
                    command=(
                        sys.executable,
                        "-m",
                        "nro.bidsify",
                        "--request",
                        record["id"],
                        "--bids-root",
                        str(self.registry.paths.bids_root),
                        "--control",
                        str(self.registry.paths.control),
                    ),
                    runtime_config=root / f"{record['id']}.json",
                )
            )
            self.registry.heartbeat_worker(self.worker_id, state="running")
            if record.get("execution"):
                from nro.bidsify.execution import stage_command

                envelope.execution = ExecutionRecipe(
                    command=stage_command(record, self.registry),
                    runtime_config=root / f"{record['id']}.json",
                )

            cancellation_store = store or IngestionStore(self.registry, branch=branch)

            def cancelled():
                if self.stop_requested or self.registry.worker_shutdown_requested(self.worker_id):
                    return True
                if cancellation_store.get(record["id"])["state"] == "cancel_requested":
                    return True
                if branch != "main":
                    from nro.orchestration.branch_store import BranchStore

                    owner = (
                        BranchStore(self.registry.paths.control).read().topology.records.get(branch)
                    )
                    return owner is None or owner.retired
                return False

            with log_path.open("a") as log:
                log_path.chmod(0o660)
                log.write(f"{utcnow()} Stage: {record['stage']}\n")
                log.flush()
                result = self.launcher.run(
                    envelope,
                    stdout=log,
                    environment=dict(os.environ),
                    poll_interval=self.poll_interval,
                    cancellation_state=lambda: (cancelled(), False),
                    heartbeat=lambda: self.registry.heartbeat_worker(
                        self.worker_id, state="running"
                    ),
                )
            if self._retire_for_service():
                return
            if result.cancelled:
                if store is None:
                    self.registry.finish_ingestion(record["id"], branch=branch, state="interrupted")
                else:
                    store.finish(record["id"], self.worker_id, state="interrupted")
            elif result.return_code != 0 or not result_path.is_file():
                changes = {
                    "issues": [
                        "Scheduled stage failed; inspect the ingestion log and retry through nro bidsify"
                    ]
                }
                if store is None:
                    self.registry.finish_ingestion(
                        record["id"], branch=branch, state="failed", changes=changes
                    )
                else:
                    store.finish(record["id"], self.worker_id, state="failed", changes=changes)
            else:
                changes = json.loads(result_path.read_text())
                state = changes.pop("state")
                if store is None:
                    self.registry.finish_ingestion(
                        record["id"], branch=branch, state=state, changes=changes
                    )
                else:
                    store.finish(record["id"], self.worker_id, state=state, changes=changes)
        except Exception as error:
            message = f"Ingestion worker failed: {type(error).__name__}: {error}"
            self._log(message)
            if log_path is not None:
                ensure_shared_directory(log_path.parent)
                with log_path.open("a", encoding="utf-8") as log:
                    log.write(message + "\n")
                    traceback.print_exc(file=log)
            changes = {"issues": [message]}
            if store is None:
                self.registry.finish_ingestion(
                    record["id"], branch=branch, state="failed", changes=changes
                )
            else:
                store.finish(record["id"], self.worker_id, state="failed", changes=changes)
        finally:
            if self.service_relief is None:
                self.registry.heartbeat_worker(self.worker_id, state="idle")
                self._expand_ready_pool()

    def _cancel_failed_descendants(self, work_item: ExecutionEnvelope) -> None:
        cancelled = self.registry.cancel_attempts_downstream_of_failure(work_item.work_item_id)
        if cancelled:
            self._log(
                f"requested cancellation of {len(cancelled)} active downstream attempt(s) "
                f"after work_item {work_item.work_item_id} failed"
            )

    def _claim(self):
        """Claim one assignment or ingestion stage; return ``(work_item, ingestion)``."""
        work_item = None
        if self.resource_class == "gpu" and hasattr(self.registry, "claim_resource_step"):
            work_item = self.registry.claim_resource_step(
                self.worker_id,
                resource_class=self.resource_class,
                memory_gb=self.memory_gb,
            )
        if work_item is None and self.resource_class != "gpu":
            work_item = self.registry.claim_ready_work_item(
                self.worker_id,
                COMPATIBLE[self.resource_class],
                memory_gb=self.memory_gb,
            )
        ingestion = None
        if work_item is None and self.resource_class == "large":
            if hasattr(self.registry, "claim_ingestion"):
                ingestion = self.registry.claim_ingestion(self.memory_gb)
            else:
                from nro.bidsify.index import IngestionIndex

                ingestion = IngestionIndex(self.registry).claim(self.worker_id, self.memory_gb)
        return work_item, ingestion

    def run(self) -> int:
        """Run the claim/execute loop until shutdown, draining, or idle timeout.

        Register and renew the worker lease, update attempts, and close the worker
        record on exit. Scientific failures are recorded per attempt.
        """
        signal.signal(signal.SIGTERM, self._signal)
        signal.signal(signal.SIGINT, self._signal)
        if self._retire_for_service():
            return 0
        self.registry.register_worker(
            self.worker_id,
            resource_class=self.resource_class,
            memory_gb=self.memory_gb,
            slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        )
        self.registry.mark_submission_running(os.environ.get("SLURM_JOB_ID", ""))
        self._log(
            f"started (Slurm job {os.environ.get('SLURM_JOB_ID', 'none')}; "
            f"class={self.resource_class}; memory={self.memory_gb} GB)"
        )
        idle_since: float | None = None
        idle_announced = False
        expansion_pending = False
        try:
            while not self.stop_requested:
                if self._retire_for_service():
                    break
                if self.registry.worker_shutdown_requested(self.worker_id):
                    self.stop_requested = True
                    self._log("shutdown requested by owning user")
                    break
                if expansion_pending:
                    expansion_pending = False
                    self._expand_ready_pool()
                if (
                    self.deadline is not None
                    and self.deadline - time.monotonic() <= self.drain_seconds
                ):
                    self.registry.heartbeat_worker(self.worker_id, state="draining")
                    self._log("draining before the Slurm wall-time limit")
                    self._submit_successor()
                    break
                try:
                    work_item, ingestion = self._claim()
                except WorkerUpgradeRequired:
                    self.upgrade_requested = True
                    self._log("the scheduler runs a new release; re-executing between claims")
                    break
                if work_item is None:
                    if ingestion is not None:
                        idle_since = None
                        idle_announced = False
                        self._execute_ingestion(ingestion)
                        if self.service_relief is not None:
                            break
                        continue
                    required_memory = self.registry.required_memory_above(
                        self.memory_gb,
                        resource_classes=COMPATIBLE[self.resource_class],
                    )
                    if required_memory is not None:
                        self._submit_adaptive_worker(required_memory)
                    self.registry.heartbeat_worker(self.worker_id, state="idle")
                    if not idle_announced:
                        self._log("idle; waiting for a ready work item")
                        idle_announced = True
                    if idle_since is None:
                        idle_since = time.monotonic()
                    if time.monotonic() - idle_since >= self.idle_timeout:
                        self._log(f"idle timeout reached after {self.idle_timeout:g}s; exiting")
                        break
                    time.sleep(self.poll_interval)
                    continue
                idle_since = None
                idle_announced = False
                attempt_id = work_item.attempt_id
                assignment = (
                    f"resource step {work_item.target_step_id!r} for work item"
                    if work_item.resource_task_id is not None
                    else "work item"
                )
                self._log(
                    f"claimed {assignment} {work_item.work_item_id} (module={work_item.module}; "
                    f"participant={subject_label(work_item.participant)}; attempt={attempt_id}); "
                    f"work-item log: {work_item.log_path}"
                )
                started_at = time.monotonic()
                self._execute(work_item)
                if self.service_relief is not None:
                    break
                self._log(
                    f"released {assignment} {work_item.work_item_id} after "
                    f"{time.monotonic() - started_at:.3f}s; {self._attempt_summary(attempt_id)}; "
                    f"work-item log: {work_item.log_path}"
                )
                # The next iteration checks for shutdown, then asks for pool
                # expansion, then claims, so a hand-off needs one shutdown poll.
                expansion_pending = True
            return 0
        except BaseException as error:
            self._log(f"fatal worker error: {type(error).__name__}: {error}")
            raise
        finally:
            if self.upgrade_requested:
                # The re-executed shell keeps this worker's record and token.
                self._log("stopped for re-execution")
            else:
                self._finish_worker()

    def _finish_worker(self) -> None:
        """Close this worker's record, hand off capacity, and clean the cache."""
        final_state = "terminated" if self.stop_requested else "exited"
        if self.service_relief != "scheduler":
            self.registry.close_worker(self.worker_id, state=final_state)
        if not self.stop_requested and self.service_relief is None:
            try:
                self._expand_ready_pool()
            except BaseException as error:
                print(
                    f"WARNING: could not supply capacity after worker exit: {error}",
                    file=sys.stderr,
                )
        self._log(f"stopped (state={final_state})")
        if self.service_relief != "scheduler":
            if hasattr(self.registry, "cleanup_cache"):
                self.registry.cleanup_cache()
            else:
                cleanup_cache(self.registry)


def build_parser() -> argparse.ArgumentParser:
    """Build the internal worker-process argument parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bids-root", default=bids_path())
    parser.add_argument("--resource-class", choices=tuple(COMPATIBLE), default="large")
    parser.add_argument("--memory-gb", type=int, default=32)
    parser.add_argument("--idle-timeout", type=float, default=30.0)
    parser.add_argument("--poll-interval", type=float, default=5.0)
    parser.add_argument("--walltime-seconds", type=float)
    parser.add_argument("--drain-seconds", type=float, default=15 * 60)
    parser.add_argument("--profile")
    parser.add_argument("--worker-id", help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Run one reusable worker until it drains or receives shutdown."""
    args = build_parser().parse_args(argv)
    faulthandler.register(signal.SIGUSR1, file=sys.__stderr__, all_threads=True)
    from nro.orchestration.scheduler_implementation import require_worker_source
    from nro.site.configuration import settings

    control = Path(settings()[0]["registry"])
    require_worker_source(control)
    direct_registry = Registry.for_project("", bids_root=args.bids_root, registry_path=control)
    from nro.orchestration.worker_client import WorkerSchedulerClient

    worker_id = args.worker_id or (
        f"{os.environ.get('SLURM_JOB_ID', 'local')}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    )
    registry = WorkerSchedulerClient(
        bids_root=Path(args.bids_root),
        control=direct_registry.paths.control,
        worker_id=worker_id,
    )
    worker = Worker(
        registry,
        resource_class=args.resource_class,
        memory_gb=args.memory_gb,
        idle_timeout=args.idle_timeout,
        poll_interval=args.poll_interval,
        walltime_seconds=args.walltime_seconds,
        drain_seconds=args.drain_seconds,
        profile=args.profile,
        worker_id=worker_id,
    )
    status = worker.run()
    if worker.upgrade_requested:
        exec_upgrade(registry, control=control, bids_root=Path(args.bids_root), argv=argv)
    raise SystemExit(status)


def exec_upgrade(registry, *, control: Path, bids_root: Path, argv: list[str] | None) -> None:
    """Re-execute this idle worker shell as the installed release.

    The new shell keeps the Slurm allocation, worker ID, fencing token, and
    event sequence. A shell already re-executed from the same digest that is
    told to upgrade again exits instead, so a mismatched binding cannot loop.
    """
    from nro.orchestration.scheduler_client import command
    from nro.orchestration.worker_protocol import SEQUENCE_ENV, TOKEN_ENV, UPGRADED_FROM_ENV

    digest = registry.source_digest
    if os.environ.get(UPGRADED_FROM_ENV) == digest:
        print("Worker re-execution did not reach a new release; exiting", file=sys.stderr)
        registry.close_worker(registry.worker_id)
        return
    try:
        endpoint = command(control, bids_root, allow_changed_checkout=True)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Worker cannot re-execute ({error}); exiting", file=sys.stderr)
        registry.close_worker(registry.worker_id)
        return
    arguments = list(sys.argv[1:] if argv is None else argv)
    if "--worker-id" not in arguments:
        arguments += ["--worker-id", registry.worker_id]
    new_argv = list(
        endpoint.source.command(
            (str(endpoint.python), "-m", "nro.orchestration.worker", *arguments),
            site=endpoint.site,
        )
    )
    environment = {
        **os.environ,
        TOKEN_ENV: registry.token,
        SEQUENCE_ENV: str(registry.sequence),
        UPGRADED_FROM_ENV: digest,
    }
    for name in ("NRO_EXECUTION_SOURCE_DIGEST", "NRO_EXECUTION_SOURCE_ROOT"):
        environment.pop(name, None)
    sys.stdout.flush()
    sys.stderr.flush()
    os.execvpe(new_argv[0], new_argv, environment)


if __name__ == "__main__":
    main()
