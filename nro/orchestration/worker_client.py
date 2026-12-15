"""Worker-side client for direct scheduler coordination."""

from __future__ import annotations

import getpass
import os
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

from nro.orchestration.contracts import ExecutionEnvelope
from nro.orchestration.dependency_state import AttemptInvalidated
from nro.orchestration.scheduler_client import SchedulerEndpoint, SchedulerError, exchange
from nro.orchestration.source_snapshots import SourceSnapshot
from nro.orchestration.worker_protocol import (
    SEQUENCE_ENV,
    TOKEN_ENV,
    WORKER_PROTOCOL,
    WorkerUpgradeRequired,
    is_upgrade,
)

WORKER_POLL_TIMEOUT_SECONDS = 60.0
WORKER_POLL_WARNING_INTERVAL_SECONDS = 60.0


class WorkerSchedulerClient:
    """Expose worker operations without giving the worker a database handle."""

    def __init__(self, *, bids_root: Path, control: Path, worker_id: str) -> None:
        """Bind the active source, site, and worker identity used by every event."""
        root = os.environ.get("NRO_EXECUTION_SOURCE_ROOT")
        digest = os.environ.get("NRO_EXECUTION_SOURCE_DIGEST")
        site = os.environ.get("NRO_SITE_CONFIG")
        if not root or not digest or not site:
            raise ValueError("Scheduled workers require a pinned source and site")
        self.paths = SimpleNamespace(
            control=Path(control).resolve(),
            bids_root=Path(bids_root).resolve(),
        )
        self.worker_id = worker_id
        # A shell re-executed into a new release keeps its fencing token and
        # event sequence, so the scheduler sees the same worker.
        self.token = os.environ.pop(TOKEN_ENV, None) or os.urandom(16).hex()
        self.sequence = int(os.environ.pop(SEQUENCE_ENV, None) or 0)
        self.source_digest = digest
        self._last_poll_warning = 0.0
        self.endpoint = SchedulerEndpoint(
            Path(control).resolve(),
            Path(bids_root).resolve(),
            SourceSnapshot(Path(root), digest),
            Path(site),
            Path(sys.executable),
        )

    def _call(self, action: str, *, durable: bool = True, **fields: Any) -> Any:
        """Send one ordered worker event and return its service result."""
        self.sequence += 1
        return exchange(
            self.endpoint,
            {
                "operation": "worker",
                "action": action,
                "worker_id": self.worker_id,
                "worker_token": self.token,
                "sequence": self.sequence,
                "worker_protocol": WORKER_PROTOCOL,
                "source_digest": self.source_digest,
                **fields,
            },
            timeout=WORKER_POLL_TIMEOUT_SECONDS if not durable else None,
            require_service=True,
            durable=durable,
        )

    def _poll(self, action: str, fallback: Any, **fields: Any) -> Any:
        """Return a conservative fallback when a scheduler poll is delayed."""
        try:
            return self._call(action, durable=False, **fields)
        except SchedulerError as error:
            if error.error_type not in (None, "RequestExpired"):
                raise
            now = time.monotonic()
            if now - self._last_poll_warning >= WORKER_POLL_WARNING_INTERVAL_SECONDS:
                print(
                    f"WARNING: scheduler poll {action!r} was delayed; the worker will retry",
                    file=sys.stderr,
                    flush=True,
                )
                self._last_poll_warning = now
            return fallback

    def register_worker(self, worker_id: str, **fields: Any) -> None:
        """Register this worker and establish its fencing token."""
        self._call(
            "register",
            user_name=getpass.getuser(),
            hostname=socket.gethostname(),
            pid=os.getpid(),
            **fields,
        )

    def heartbeat_worker(self, worker_id: str, *, state: str, **_fields: Any) -> None:
        """Refresh this worker's registry lease through the scheduler."""
        self._poll("heartbeat", None, state=state)

    def worker_checkin(
        self, worker_id: str, *, state: str, attempt_id: int | None = None
    ) -> dict[str, bool]:
        """Renew the worker lease and read cancellation state in one poll."""
        if worker_id != self.worker_id:
            raise ValueError("Worker identity differs from the scheduler client binding")
        fallback = {
            "shutdown_requested": False,
            "attempt_cancel_requested": False,
        }
        value = self._poll("check_in", fallback, state=state, attempt_id=attempt_id)
        if not isinstance(value, dict):
            return fallback
        return {
            "shutdown_requested": bool(value.get("shutdown_requested")),
            "attempt_cancel_requested": bool(value.get("attempt_cancel_requested")),
        }

    def worker_shutdown_requested(self, worker_id: str) -> bool:
        """Return whether the scheduler requests this worker to shut down."""
        return bool(self._poll("shutdown_requested", False))

    def mark_submission_running(self, slurm_job_id: str) -> None:
        """Associate this running worker with its Slurm submission."""
        self._call("submission_running", slurm_job_id=slurm_job_id)

    def mark_submission_complete(self, slurm_job_id: str | None) -> None:
        """Mark this worker's Slurm submission complete when it has one."""
        self._call("submission_complete", slurm_job_id=slurm_job_id)

    def claim_ready_work_item(
        self, worker_id: str, resource_classes: Sequence[str], *, memory_gb: int = 32
    ) -> ExecutionEnvelope | None:
        """Claim one compatible derivative assignment, if any is ready."""
        value = self._call("claim", resource_classes=list(resource_classes), memory_gb=memory_gb)
        if is_upgrade(value):
            raise WorkerUpgradeRequired
        return None if value is None else ExecutionEnvelope.from_dict(value)

    def claim_resource_step(
        self, worker_id: str, *, resource_class: str, memory_gb: int
    ) -> ExecutionEnvelope | None:
        """Claim one ready runner step for this worker's exact resource class."""
        if worker_id != self.worker_id:
            raise ValueError("Worker identity differs from the scheduler client binding")
        value = self._call(
            "claim_resource_step", resource_class=resource_class, memory_gb=memory_gb
        )
        if is_upgrade(value):
            raise WorkerUpgradeRequired
        return None if value is None else ExecutionEnvelope.from_dict(value)

    def defer_resource_step(
        self,
        attempt_id: int,
        *,
        step_id: str,
        resource_class: str,
        memory_gb: int,
    ) -> int:
        """Release an attempt after queuing one resource-specific runner step."""
        return int(
            self._call(
                "defer_resource_step",
                attempt_id=attempt_id,
                step_id=step_id,
                resource_class=resource_class,
                memory_gb=memory_gb,
            )
        )

    def finish_resource_step(
        self, task_id: int, attempt_id: int, *, state: str, **fields: Any
    ) -> None:
        """Publish the terminal result of one resource-specific runner step."""
        self._call(
            "finish_resource_step",
            task_id=task_id,
            attempt_id=attempt_id,
            state=state,
            **fields,
        )

    def claim_ingestion(self, memory_gb: int) -> dict | None:
        """Claim one compatible ingestion stage, if any is ready."""
        value = self._call("claim_ingestion", memory_gb=memory_gb)
        if is_upgrade(value):
            raise WorkerUpgradeRequired
        return value

    def finish_ingestion(self, request_id: str, *, branch: str, state: str, changes=None) -> None:
        """Publish the terminal result of an ingestion stage."""
        self._call(
            "finish_ingestion",
            request_id=request_id,
            branch=branch,
            state=state,
            changes=changes,
        )

    def attempt_cancel_requested(self, attempt_id: int) -> bool:
        """Return whether the scheduler has cancelled an attempt."""
        return bool(self._poll("attempt_cancel_requested", False, attempt_id=attempt_id))

    def record_attempt_process(self, attempt_id: int, process_group_id: int) -> None:
        """Record the process group supervised for an attempt."""
        self._call("attempt_process", attempt_id=attempt_id, process_group_id=process_group_id)

    def finish_attempt(self, attempt_id: int, **fields: Any) -> None:
        """Publish an attempt's terminal state and optional error details."""
        self._call("finish_attempt", attempt_id=attempt_id, **fields)

    def record_oom(self, attempt_id: int, *, message: str) -> int | None:
        """Record an out-of-memory result and return its retry tier."""
        value = self._call("record_oom", attempt_id=attempt_id, message=message)
        return None if value is None else int(value)

    def cancel_attempts_downstream_of_failure(self, work_item_id: int) -> list[dict]:
        """Cancel active consumers of a failed work item."""
        return self._call("cancel_failed_descendants", work_item_id=work_item_id)

    def runner_graph_signature(self, work_item_id: int) -> str:
        """Return the current transitive graph signature for a work item."""
        return str(self._call("runner_graph_signature", work_item_id=work_item_id))

    def attempt_summary(self, attempt_id: int) -> str:
        """Return a concise summary of an attempt's saved state."""
        return str(
            self._poll(
                "attempt_summary",
                "attempt state unavailable while the scheduler is busy",
                attempt_id=attempt_id,
            )
        )

    def record_completion(
        self, *, work_item_id: int, attempt_id: int, outputs: Sequence[Path]
    ) -> dict:
        """Validate outputs and commit the completion record."""
        try:
            return self._call(
                "record_completion",
                work_item_id=work_item_id,
                attempt_id=attempt_id,
                outputs=[str(path) for path in outputs],
            )
        except SchedulerError as error:
            if error.error_type == "AttemptInvalidated":
                raise AttemptInvalidated(str(error)) from error
            raise

    def required_memory_above(
        self, memory_gb: int, *, resource_classes: Sequence[str] = ()
    ) -> int | None:
        """Return the smallest ready memory tier above this worker's capacity."""
        value = self._poll(
            "required_memory",
            None,
            memory_gb=memory_gb,
            resource_classes=list(resource_classes),
        )
        return None if value is None else int(value)

    def request_capacity(
        self,
        kind: str,
        *,
        resource_class: str,
        memory_gb: int,
        profile: str | None = None,
    ) -> None:
        """Ask the controller to supply eligible worker capacity."""
        self._call(
            "request_capacity",
            kind=kind,
            resource_class=resource_class,
            memory_gb=memory_gb,
            profile=profile,
        )

    def close_worker(self, worker_id: str, *, state: str = "exited") -> None:
        """Publish this worker's terminal state."""
        self._call("close", state=state)

    def cleanup_cache(self) -> None:
        """Ask the controller to remove unreferenced execution captures."""
        self._call("cleanup_cache")
