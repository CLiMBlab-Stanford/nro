"""Run the ephemeral service that owns the central scheduler registry."""

import argparse
import contextlib
import faulthandler
import fcntl
import json
import os
import queue
import signal
import socket
import sqlite3
import sys
import threading
import time
import traceback
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from nro.definitions.store import fingerprint
from nro.orchestration.artifact_resolution import (
    has_legacy_citations,
    requested_closures,
    scientific_contracts,
    without_legacy_contracts,
)
from nro.orchestration.branch_admission import _admit_resolved
from nro.orchestration.branch_reconciliation import (
    candidates_locked,
    remember_fingerprints,
    resolve_payload,
)
from nro.orchestration.branch_store import BranchStore
from nro.orchestration.compiled_request import decode_spec
from nro.orchestration.execution_context import ExecutionContext
from nro.orchestration.process_memory import memory_summary
from nro.orchestration.registry import (
    RegistryLockTimeout,
    SessionMutex,
    require_request_owner,
)
from nro.orchestration.resources import (
    LONG_CPU_RESOURCE_CLASS,
    SCHEDULABLE_RESOURCE_CLASSES,
    memory_tiers,
)
from nro.orchestration.scheduler_bus import DEFAULT_IDLE_GRACE_SECONDS, HEARTBEAT_SECONDS
from nro.orchestration.scheduler_maintenance import (
    reconcile_execution_allocations,
    refresh_scheduler_state,
)
from nro.orchestration.scheduler_operations import (
    installation_activity,
    installation_prepare,
    installation_progress,
    pool_operation,
    require_environment_idle,
    status,
    stop,
    supply,
    supply_needed,
)
from nro.orchestration.source_snapshots import SourceSnapshot
from nro.orchestration.sql_values import JSON_VALUES, chunks, json_values
from nro.site.configuration import protected_site_fingerprint

_STOP = False
_PLANNING_STOP = threading.Event()
# Set when this scheduler hands its launch claim to a replacement controller.
_HANDOFF_TARGET: dict | None = None
_HANDOFF = None
# Set by a reload request: the serve loop stops, keeps its launch claim and
# replaces this process with the installed release under the same token.
_RELOAD: dict | None = None
RELOAD_PREVIOUS_ENV = "NRO_RELOAD_PREVIOUS"
# Set when a failed reload re-executes the previous release, which then keeps
# the reloading lease fresh until it activates.
RELOAD_RESTORING_ENV = "NRO_RELOAD_RESTORING"
MAINTENANCE_INTERVAL_SECONDS = 30.0
STATUS_PUBLISH_INTERVAL_SECONDS = 1.0
# Building a snapshot reads every work item under the registry lock. While
# requests keep arriving, publish at most this often.
STATUS_MAX_STALENESS_SECONDS = 30.0
BACKGROUND_QUIET_SECONDS = 2.0
WORKER_CHECKIN_BATCH_SECONDS = 0.5
WORKER_CHECKIN_BATCH_LIMIT = 256
# Durable worker requests that only make short registry changes run together
# in one transaction per batch. A batch gathers requests for up to
# DURABLE_BATCH_SECONDS and stops taking more once it has run for
# DURABLE_BATCH_BUDGET_SECONDS, so it never holds the registry for long.
DURABLE_BATCH_SECONDS = 0.05
DURABLE_BATCH_LIMIT = 128
DURABLE_BATCH_BUDGET_SECONDS = 0.25
# record_completion inventories outputs on shared storage between its
# transactions, successor and adaptive capacity requests call sbatch, and
# ingestion stages files. Those keep separate transactions.
_BATCHED_WORKER_ACTIONS = frozenset(
    {
        "attempt_cancel_requested",
        "attempt_process",
        "cancel_failed_descendants",
        "claim",
        "claim_resource_step",
        "close",
        "defer_resource_step",
        "finish_attempt",
        "finish_resource_step",
        "record_oom",
        "register",
        "runner_graph_signature",
        "submission_complete",
        "submission_running",
    }
)
# Every worker asks for pool expansion after each release. One capacity pass
# per interval serves a whole wave of releases.
CAPACITY_MIN_INTERVAL_SECONDS = 10.0
_CAPACITY_REQUEST_PREFIX = "capacity_request:"
_EXPIRED_RESPONSE = {
    "error": "The caller stopped waiting before the scheduler served this request",
    "error_type": "RequestExpired",
}
# The watchdog dumps every thread's stack once the service loop or the
# registry session lock has made no progress for the first interval, and
# exits after the second so that a client starts a replacement scheduler.
SCHEDULER_STALL_DUMP_SECONDS = 120.0
SCHEDULER_STALL_EXIT_SECONDS = 900.0
SCHEDULER_STALL_EXIT_CODE = 75
WATCHDOG_POLL_SECONDS = 5.0
# A replacement scheduler replays recorded requests. Exiting while a request
# holds the registry would replay that request into the same stall, so only
# background work may trigger an exit.
_BACKGROUND_THREAD_PREFIXES = (
    "MainThread",
    "scheduler-maintenance",
    "scheduler-reconciliation",
    "scheduler-capacity",
)


class _ActivitySignal:
    """Count cross-thread activity without losing a concurrent notification."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._count = 0

    def set(self) -> None:
        """Record one or more events for the service loop."""
        with self._lock:
            self._count += 1

    def consume(self) -> bool:
        """Atomically report and clear activity observed so far."""
        with self._lock:
            active = bool(self._count)
            self._count = 0
            return active


class _TimestampedStream:
    """Prefix each line written to a text stream with a UTC timestamp."""

    def __init__(self, stream) -> None:
        self._stream = stream
        self._lock = threading.Lock()
        self._line_start = True

    def write(self, text: str) -> int:
        with self._lock:
            pieces = []
            for line in text.splitlines(keepends=True):
                if self._line_start:
                    pieces.append(datetime.now(timezone.utc).isoformat() + " ")
                pieces.append(line)
                self._line_start = line.endswith("\n")
            self._stream.write("".join(pieces))
        return len(text)

    def flush(self) -> None:
        self._stream.flush()

    def fileno(self) -> int:
        return self._stream.fileno()

    def __getattr__(self, name: str):
        return getattr(self._stream, name)


def _install_diagnostics() -> None:
    """Timestamp service output and dump all thread stacks on SIGUSR1."""
    if not isinstance(sys.stdout, _TimestampedStream):
        sys.stdout = _TimestampedStream(sys.stdout)
    if not isinstance(sys.stderr, _TimestampedStream):
        sys.stderr = _TimestampedStream(sys.stderr)
    faulthandler.register(signal.SIGUSR1, file=sys.__stderr__, all_threads=True)


class _StallWatchdog:
    """Exit a scheduler whose background work stopped the service loop.

    A stuck scheduler keeps renewing its lease from the heartbeat thread, so
    clients would otherwise wait on it indefinitely. After the exit, the lease
    expires and the next client starts a replacement that replays durable
    requests. A stall inside a request is reported with a stack dump at each
    ``dump_after`` interval but never ends the process.
    """

    def __init__(
        self,
        mutex,
        *,
        dump_after: float = SCHEDULER_STALL_DUMP_SECONDS,
        exit_after: float = SCHEDULER_STALL_EXIT_SECONDS,
        poll: float = WATCHDOG_POLL_SECONDS,
        exit_process: Callable[[int], None] = os._exit,
    ) -> None:
        self.mutex = mutex
        self.dump_after = dump_after
        self.exit_after = exit_after
        self.poll = poll
        self.exit_process = exit_process
        self.progress = time.monotonic()
        self._stop = threading.Event()
        self._dumped_at: float | None = None
        self._thread = threading.Thread(target=self._run, name="scheduler-watchdog", daemon=True)

    def beat(self) -> None:
        """Record one completed service-loop iteration."""
        self.progress = time.monotonic()

    def start(self) -> None:
        self.progress = time.monotonic()
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def stall(self, now: float | None = None) -> tuple[float, str, bool]:
        """Return the longest stall in seconds, what it is, and if it may exit."""
        now = time.monotonic() if now is None else now
        stalled = now - self.progress
        what = "the service loop"
        holder = getattr(self.mutex, "holder", None)
        held_since = getattr(self.mutex, "held_since", None)
        # The service loop waits on the registry lock, so a lock held by a
        # request also stalls the loop. Attribute the stall to its holder.
        if held_since is not None and now - held_since >= min(stalled, self.dump_after):
            stalled = max(stalled, now - held_since)
            what = f"the registry session lock held by {holder}"
        else:
            holder = None
        exit_allowed = holder is None or str(holder).startswith(_BACKGROUND_THREAD_PREFIXES)
        return stalled, what, exit_allowed

    def check(self, now: float | None = None) -> bool:
        """Dump or exit as the stall requires; return whether it exited."""
        stalled, what, exit_allowed = self.stall(now)
        if stalled < self.dump_after:
            self._dumped_at = None
            return False
        exiting = exit_allowed and stalled >= self.exit_after
        if self._dumped_at is None or stalled - self._dumped_at >= self.dump_after or exiting:
            print(
                f"WARNING: scheduler stall: {what} has made no progress for {stalled:.0f}s",
                file=sys.stderr,
                flush=True,
            )
            faulthandler.dump_traceback(file=sys.__stderr__, all_threads=True)
            self._dumped_at = stalled
        if exiting:
            print(
                f"Scheduler exiting with status {SCHEDULER_STALL_EXIT_CODE} after a "
                f"{stalled:.0f}s stall so that a replacement can serve requests",
                file=sys.stderr,
                flush=True,
            )
            self.exit_process(SCHEDULER_STALL_EXIT_CODE)
            return True
        return False

    def _run(self) -> None:
        while not self._stop.wait(self.poll):
            if self.check():
                return


def _request_stop(_signum, _frame) -> None:
    global _STOP
    _STOP = True
    _PLANNING_STOP.set()


def _request_handoff(target: dict | None) -> None:
    """Stop serving so teardown can transfer the launch claim to ``target``."""
    global _STOP, _HANDOFF_TARGET
    _HANDOFF_TARGET = target
    _STOP = True
    _PLANNING_STOP.set()


def _rejoin_pool(user: str | None) -> None:
    """Return a running user to the pool and stop any retirement.

    If the scheduler's own user has left, the scheduler stays up and moves to
    the first agent that joins.
    """
    from nro.orchestration.submission_agents import current_broker

    broker = current_broker()
    if broker is None:
        return
    if user:
        broker.rejoin(str(user))
    if broker.retiring:
        broker.retiring = False
        if _HANDOFF is not None:
            _HANDOFF.retire_deadline = None
        print("A new run arrived; the scheduler stopped retiring", flush=True)
    _resume_handoff()


def _resume_handoff() -> None:
    """Hand off to a live agent if the scheduler's user left the pool."""
    from nro.orchestration.submission_agents import current_broker

    broker = current_broker()
    handoff = _HANDOFF
    if (
        broker is None
        or handoff is None
        or broker.retiring
        or handoff.target is not None
        or not broker.is_drained(broker.owner)
        or not broker.ranked(exclude={broker.owner})
    ):
        return
    threading.Thread(
        target=handoff.start,
        kwargs={"departing": broker.owner, "now": False},
        name="scheduler-handoff-start",
        daemon=True,
    ).start()


def _retirement_complete(registry) -> bool:
    """Return whether a retiring scheduler may exit."""
    from nro.orchestration.submission_agents import current_broker
    from nro.orchestration.worker_control import active_pool_members

    broker = current_broker()
    if broker is None or not broker.retiring:
        return False
    deadline = _HANDOFF.retire_deadline if _HANDOFF is not None else None
    if deadline is not None and time.monotonic() >= deadline:
        return True
    workers, jobs = active_pool_members(registry.worker_pool_activity())
    return not workers and not jobs


def _renewal_schedule() -> tuple[float, float] | None:
    """Return monotonic times to submit a successor and to hand off at the latest.

    Returns ``None`` outside Slurm or when the job's time limit is unknown.
    """
    from nro.orchestration import slurm_jobs
    from nro.orchestration.scheduler_handoff import RENEWAL_FRACTION, RENEWAL_MARGIN_SECONDS

    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id or os.environ.get("NRO_SCHEDULER_LOCAL") == "1":
        return None
    window = slurm_jobs.time_window(job_id)
    if window is None:
        print("WARNING: scheduler time limit unknown; it will not renew itself", flush=True)
        return None
    limit, elapsed = window
    now = time.monotonic()
    return (
        now + max(0.0, RENEWAL_FRACTION * limit - elapsed),
        now + max(0.0, limit - elapsed - RENEWAL_MARGIN_SECONDS),
    )


def _start_renewal(deadline: float) -> None:
    """Submit a successor controller in the background."""
    from nro.orchestration.scheduler_bus import submit_controller

    handoff = _HANDOFF
    if handoff is None:
        return
    threading.Thread(
        target=handoff.renew,
        kwargs={"submit": submit_controller, "deadline": deadline},
        name="scheduler-renewal-start",
        daemon=True,
    ).start()


def _install_submission_broker(registry, control: Path, token: str, values: dict) -> None:
    """Create this process's agent broker and handoff controller."""
    global _HANDOFF
    from nro.orchestration.scheduler_handoff import Handoff, scheduler_user
    from nro.orchestration.submission_agents import (
        SubmissionBroker,
        fairshare_score,
        install_broker,
        load_drained_users,
        save_drained_users,
    )

    broker = SubmissionBroker(
        drained=load_drained_users(registry),
        persist_drained=lambda users: save_drained_users(registry, users),
        owner=scheduler_user(),
        # Workers are submitted under the site account, so its fairshare counts.
        score=lambda user: fairshare_score(user, values.get("account") or None),
    )
    install_broker(broker)

    def write_controller(new_token: str) -> Path:
        from nro.orchestration.scheduler_bus import write_controller_script
        from nro.orchestration.scheduler_implementation import capture_worker_implementation
        from nro.site.configuration import scheduler_partition, settings

        source, site, python = capture_worker_implementation(
            control, registry.paths.bids_root, check_checkout=False
        )
        # The replacement uses the site's current scheduler resources, not the
        # values this process started with.
        current = settings(path=site)[0]
        return write_controller_script(
            control,
            bids_root=registry.paths.bids_root,
            token=new_token,
            source=source,
            site=site,
            python=python,
            partition=scheduler_partition(current),
            account=current.get("account") or None,
            time_hours=int(current["scheduler_time"]),
            memory_gb=int(current["scheduler_memory"]),
            cpus=int(current["scheduler_cpus"]),
        )

    _HANDOFF = Handoff(
        control=control,
        token=token,
        broker=broker,
        write_controller=write_controller,
        request_stop=_request_handoff,
    )


@contextmanager
def _installation_access(checkout: Path, payloads: tuple[dict, ...]):
    """Hold one shared maintenance guard for an admission batch."""
    record_path = checkout / ".nro-installation.json"
    if not record_path.exists():
        yield
        return
    lock = checkout / ".nro-install.lock"
    if not lock.is_file():
        raise ValueError("Installed checkout lacks its maintenance lock; rerun installation")
    with lock.open("rb") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("The submitting installation is undergoing maintenance") from error
        record = json.loads(record_path.read_text())
        if record.get("checkout") != str(checkout) or not record.get("ready"):
            raise ValueError("The submitting installation is not ready")
        expected_python = str(Path(record["environment"]) / "bin/python")
        if any(payload.get("python") != expected_python for payload in payloads):
            raise ValueError("Request interpreter does not match the installed environment")
        yield


def admit(
    registry,
    payload: dict,
    *,
    checkout: Path,
    site_values: dict,
    assess: bool = True,
    source_verified: bool = False,
    request_id: str | None = None,
) -> str:
    """Keep an installed environment out of maintenance until demand is published."""
    with _installation_access(checkout, (payload,)):
        return _admit(
            registry,
            payload,
            checkout=checkout,
            site_values=site_values,
            assess=assess,
            source_verified=source_verified,
            request_id=request_id,
        )


def admit_many(
    registry,
    entries: list[dict],
    *,
    checkout: Path,
    site_values: dict,
    message_id: str = "direct",
    progress: Callable[[str], None] | None = None,
) -> list[str]:
    """Admit one invocation's requests after one source check and registry assessment."""
    if progress is not None:
        progress("Inspecting existing artifacts")
    with registry.connection() as db:
        maintenance = db.execute(
            "SELECT value FROM metadata WHERE key='maintenance_mode'"
        ).fetchone()
    if maintenance is not None:
        raise ValueError(f"Shared registry is undergoing {maintenance[0]} maintenance")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Admission batch must contain at least one request")
    projects = []
    sources = {}
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"project", "payload"}:
            raise ValueError("Invalid admission batch entry")
        project, payload = entry["project"], entry["payload"]
        if not isinstance(project, str) or not project or payload.get("project") != project:
            raise ValueError("Admission batch project does not match its payload")
        projects.append(project)
        descriptor = payload.get("source")
        if not isinstance(descriptor, dict) or set(descriptor) != {"root", "digest"}:
            raise ValueError("Admission batch has an invalid source")
        sources[(descriptor["root"], descriptor["digest"])] = SourceSnapshot(
            Path(descriptor["root"]), descriptor["digest"]
        )
    for source in sources.values():
        source.verify_manifest()
    requested_contracts: dict[str, set[str]] = {}
    for entry in entries:
        contracts = entry["payload"].get("contracts")
        if not isinstance(contracts, dict) or has_legacy_citations(contracts):
            requested_contracts = {}
            break
        project = entry["project"]
        requested_contracts.setdefault(project, set()).update(
            requested_closures(contracts).values()
        )

    candidate_cache = {}
    reusable_ids: set[int] = set()
    computed_fingerprints: dict[int, tuple[str, str]] = {}
    if requested_contracts:
        with registry.connection() as db:
            candidate_cache = {
                project: candidates_locked(
                    db,
                    project,
                    fresh_only=False,
                    contract_fingerprints=fingerprints,
                    computed=computed_fingerprints,
                )
                for project, fingerprints in requested_contracts.items()
            }
            candidate_ids = {
                int(candidate.evidence["work_item_id"])
                for candidates in candidate_cache.values()
                for candidate in candidates
            }
        if candidate_ids:
            if progress is not None:
                count = len(candidate_ids)
                noun = "artifact" if count == 1 else "artifacts"
                progress(f"Inspecting {count:,} reusable {noun}")
            from nro.orchestration.artifact_validation import assess_cached_artifacts

            reusable_ids = assess_cached_artifacts(registry, candidate_ids)
    else:
        # Protocol-one requests normally supply detached scientific contracts.
        # Retain the broad fallback for an older or diagnostic caller.
        from nro.orchestration.manifests import assess_registry

        assess_registry(registry, projects=tuple(dict.fromkeys(projects)), compiled=False)
    from nro.orchestration.registry import Registry

    branches = BranchStore(registry.paths.control)
    expected_site = protected_site_fingerprint(Path(site_values["definitions"]))
    payloads = tuple(entry["payload"] for entry in entries)
    results = []
    if progress is not None:
        progress("Registering requested work")
    with _installation_access(checkout, payloads), branches._lock():
        topology = branches.read().topology
        with registry.connection(write=True) as db:
            remember_fingerprints(db, computed_fingerprints)
            if candidate_cache:
                current: dict[int, tuple[str, int]] = {}
                ordered = tuple(sorted(reusable_ids))
                for chunk in chunks(ordered):
                    current.update(
                        {
                            int(row["id"]): (
                                str(row["artifact_state"]),
                                int(row["current_generation"]),
                            )
                            for row in db.execute(
                                f"""SELECT id,artifact_state,current_generation FROM work_items
                                    WHERE id IN ({JSON_VALUES})""",
                                (json_values(chunk),),
                            )
                        }
                    )
                candidates = {
                    project: tuple(
                        candidate
                        for candidate in candidate_cache.get(project, ())
                        if current.get(int(candidate.evidence["work_item_id"]))
                        == ("fresh", int(candidate.generation))
                    )
                    for project in dict.fromkeys(projects)
                }
            else:
                fallback_fingerprints: dict[int, tuple[str, str]] = {}
                candidates = {
                    project: candidates_locked(
                        db,
                        project,
                        contract_fingerprints=requested_contracts.get(project),
                        computed=fallback_fingerprints,
                    )
                    for project in dict.fromkeys(projects)
                }
                remember_fingerprints(db, fallback_fingerprints)
            for index, entry in enumerate(entries):
                project = entry["project"]
                project_registry = Registry.for_project(
                    project,
                    bids_root=registry.paths.bids_root,
                    registry_path=registry.paths.control,
                )
                results.append(
                    _admit(
                        project_registry,
                        entry["payload"],
                        checkout=checkout,
                        site_values=site_values,
                        assess=False,
                        source_verified=True,
                        request_id=f"{message_id}-{index}",
                        expected_site=expected_site,
                        locked=(topology, db, candidates[project]),
                    )
                )
    return results


def _admit(
    registry,
    payload: dict,
    *,
    checkout: Path,
    site_values: dict,
    assess: bool = True,
    source_verified: bool = False,
    request_id: str | None = None,
    expected_site: str | None = None,
    locked: tuple[object, object, tuple] | None = None,
) -> str:
    """Validate and admit a detached graph without opening its scientific registry.

    The transport holds the cache publication lock until this call returns.
    Scientific revisions reject delayed requests from another checkout of the
    same branch. Central registration authorizes the checkout, while the source
    digest binds the request to the captured implementation.
    """
    branches = BranchStore(registry.paths.control)
    source = SourceSnapshot(Path(payload["source"]["root"]), payload["source"]["digest"])
    if not source_verified:
        source.verify()
    if type(payload.get("demand", True)) is not bool:
        raise ValueError("Demand must be a boolean")
    if type(payload["concurrency"]) is not int or payload["concurrency"] < 1:
        raise ValueError("Concurrency must be a positive integer")
    if not Path(payload["python"]).is_absolute() or not Path(payload["python"]).is_file():
        raise ValueError("The job interpreter is unavailable")
    context = ExecutionContext.from_dict(payload["context"])
    expected_site = expected_site or protected_site_fingerprint(Path(site_values["definitions"]))
    if payload.get("site_fingerprint") != expected_site:
        raise ValueError(
            "Request site definitions differ from the central protected site; "
            "refresh the branch definitions before retrying"
        )
    if any(
        getattr(context.paths, key) != Path(site_values[key]).resolve()
        for key in ("bids", "work", "development")
    ):
        raise ValueError("Compiled request paths differ from the central site")
    if context.project != registry.paths.project:
        raise ValueError("Compiled request belongs to another project")
    specs = tuple(decode_spec(value) for value in payload["specifications"])
    # A checkout running a release before schema 30 cites parents by contract
    # fingerprint. Compile the same specifications here instead.
    payload = without_legacy_contracts(payload)
    contracts = payload.get("contracts")
    if contracts is None:
        contracts = scientific_contracts(specs)
    elif (
        not isinstance(contracts, dict)
        or set(contracts) != {spec.key for spec in specs}
        or not all(isinstance(value, dict) for value in contracts.values())
    ):
        raise ValueError("Scientific contracts must cover the complete request")
    if set(payload["revisions"]) != set(contracts):
        raise ValueError("Scientific revisions must cover the complete request")
    if assess:
        from nro.orchestration.manifests import assess_registry

        assess_registry(registry, projects=(context.project,), compiled=False)
    if payload["branch"] == "main":
        from nro.orchestration.scheduler_implementation import implementation_path

        active = json.loads(implementation_path(registry.paths.control).read_text())
        if (
            Path(str(active.get("checkout", ""))).resolve() != checkout.resolve()
            or active.get("release") != payload["release"]
            or active.get("source_digest") != source.digest
        ):
            raise ValueError("Main request does not match its approved release")

    def publish(topology, db, candidates) -> str:
        name = topology.registered_checkout(checkout)
        if (
            name != payload["branch"]
            or topology.records[name].registry_id != payload["registry_id"]
        ):
            raise ValueError("Request ownership does not match the submitting checkout")
        existing_revisions = {
            str(row["logical_key"]): (int(row["revision"]), str(row["fingerprint"]))
            for row in db.execute(
                """SELECT logical_key,revision,fingerprint FROM compiled_revisions
                   WHERE registry_id=?""",
                (payload["registry_id"],),
            )
        }
        changed_revisions = []
        for key, contract in contracts.items():
            revision = payload["revisions"][key]
            if type(revision) is not int or revision < 1:
                raise ValueError("Scientific revisions must be positive integers")
            digest = fingerprint(contract)
            current = existing_revisions.get(key)
            if current and (
                revision < current[0] or (revision == current[0] and digest != current[1])
            ):
                raise ValueError(
                    "A newer scientific request was admitted; refresh this checkout before retrying"
                )
            if current != (revision, digest):
                changed_revisions.append((payload["registry_id"], key, revision, digest))
        db.executemany(
            """INSERT INTO compiled_revisions VALUES (?,?,?,?)
            ON CONFLICT(registry_id,logical_key) DO UPDATE SET revision=excluded.revision,
            fingerprint=excluded.fingerprint""",
            changed_revisions,
        )
        plan = resolve_payload(topology, payload, candidates)
        return _admit_resolved(registry, db, plan, payload, request_id=request_id)

    if locked is not None:
        return publish(*locked)
    with branches._lock():
        topology = branches.read().topology
        with registry.connection(write=True) as db:
            return publish(topology, db, candidates_locked(db, context.project))


def _validate_worker_event_locked(db, message: dict, *, registering: bool = False) -> None:
    """Validate one worker event through an existing registry transaction."""
    worker_id = str(message["worker_id"])
    token = str(message["worker_token"])
    sequence = int(message["sequence"])
    token_key = f"worker_token:{worker_id}"
    sequence_key = f"worker_sequence:{worker_id}"
    current_token = db.execute("SELECT value FROM metadata WHERE key=?", (token_key,)).fetchone()
    current_sequence = db.execute(
        "SELECT value FROM metadata WHERE key=?", (sequence_key,)
    ).fetchone()
    if registering:
        if current_token is not None and current_token[0] != token:
            worker = db.execute("SELECT state FROM workers WHERE id=?", (worker_id,)).fetchone()
            if worker is not None and worker[0] not in {"exited", "terminated", "lost"}:
                raise ValueError("Worker identity is already owned by another process")
        previous = 0
    else:
        if current_token is None or current_token[0] != token:
            raise ValueError("Worker fencing token is obsolete")
        previous = int(current_sequence[0]) if current_sequence else 0
    if sequence < previous:
        raise ValueError("Worker event sequence predates its applied predecessor")


def _validate_worker_event(registry, message: dict, *, registering: bool = False) -> None:
    """Fence stale workers and reject events older than the last applied sequence.

    The check only reads. A rejected event therefore costs no write
    transaction, and an accepted one commits its sequence afterwards.
    """
    with registry.connection() as db:
        _validate_worker_event_locked(db, message, registering=registering)


def _commit_worker_event_locked(db, message: dict) -> None:
    """Advance one worker sequence through an existing registry transaction."""
    worker_id = str(message["worker_id"])
    token = str(message["worker_token"])
    sequence = int(message["sequence"])
    token_key = f"worker_token:{worker_id}"
    sequence_key = f"worker_sequence:{worker_id}"
    db.execute(
        "INSERT INTO metadata(key,value) VALUES (?,?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (token_key, token),
    )
    db.execute(
        "INSERT INTO metadata(key,value) VALUES (?,?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (sequence_key, str(sequence)),
    )


def _commit_worker_event(registry, message: dict) -> None:
    """Advance a worker sequence only after its operation has succeeded."""
    with registry.connection(write=True) as db:
        _commit_worker_event_locked(db, message)


def _apply_worker_checkin_batch(registry, messages: tuple[dict, ...]) -> list[dict]:
    """Commit coalescible worker lease traffic in one transaction."""
    from nro.orchestration.registry import WORKER_LEASE_SECONDS, renew_worker_lease, utcnow

    responses: list[dict] = []
    lease_expires_at = time.time() + WORKER_LEASE_SECONDS
    updated_at = utcnow()
    with registry.connection(write=True) as db:
        for message in messages:
            try:
                _validate_worker_event_locked(db, message)
            except ValueError as error:
                responses.append({"error": str(error), "error_type": type(error).__name__})
                continue
            worker_id = str(message["worker_id"])
            renew_worker_lease(
                db,
                worker_id,
                state=message["state"],
                lease_expires_at=lease_expires_at,
                updated_at=updated_at,
            )
            result = None
            if message["action"] == "check_in":
                worker = db.execute("SELECT state FROM workers WHERE id=?", (worker_id,)).fetchone()
                attempt_id = message.get("attempt_id")
                attempt = (
                    db.execute(
                        "SELECT state FROM attempts WHERE id=?", (int(attempt_id),)
                    ).fetchone()
                    if attempt_id is not None
                    else None
                )
                result = {
                    "shutdown_requested": bool(worker and worker["state"] == "shutdown_requested"),
                    "attempt_cancel_requested": bool(
                        attempt and attempt["state"] == "cancel_requested"
                    ),
                }
            _commit_worker_event_locked(db, message)
            responses.append({"result": result})
    return responses


# Within a batch, events that free or report on capacity run before claims, so
# a slot released in the same batch can be claimed immediately.
_RELEASING_WORKER_ACTIONS = frozenset(
    {
        "cancel_failed_descendants",
        "close",
        "finish_attempt",
        "finish_resource_step",
        "record_oom",
        "submission_complete",
    }
)
_CLAIMING_WORKER_ACTIONS = frozenset({"claim", "claim_resource_step"})
# Non-durable worker requests that read a little state and advance the
# worker's event sequence. They share the durable batch's commit.
_BATCHED_WORKER_POLLS = frozenset(
    {"attempt_cancel_requested", "attempt_summary", "check_in", "heartbeat", "shutdown_requested"}
)


def _batch_rank(args: tuple) -> int:
    """Order batched calls: releases first, claims last, others in between."""
    record = next((value for value in args if isinstance(value, dict) and "payload" in value), None)
    action = (record or {}).get("payload", {}).get("action")
    if action in _RELEASING_WORKER_ACTIONS:
        return 0
    if action in _CLAIMING_WORKER_ACTIONS:
        return 2
    return 1


def _batched_worker_request(payload: dict) -> bool:
    """Return whether a durable worker request may join a shared transaction."""
    action = payload.get("action")
    if action == "request_capacity":
        return payload.get("kind") == "expand"
    return action in _BATCHED_WORKER_ACTIONS


class _DurableBatcher:
    """Run queued durable requests in one registry transaction per batch.

    The batcher behaves like an executor for ``RequestCoordinator``. Each
    request registers itself, runs, and stores its response inside the batch
    transaction, so a batch costs one commit however many requests it holds.
    Futures resolve only after that commit. If the commit fails, every request
    in the batch fails and is retried under its own identity.
    """

    registers_in_batch = True
    _STOP = object()

    def __init__(
        self,
        registry,
        *,
        interval: float = DURABLE_BATCH_SECONDS,
        limit: int = DURABLE_BATCH_LIMIT,
        budget: float = DURABLE_BATCH_BUDGET_SECONDS,
    ) -> None:
        self.registry = registry
        self.interval = interval
        self.limit = limit
        self.budget = budget
        self._queue: queue.Queue = queue.Queue()
        self._carry: list = []
        self._thread = threading.Thread(target=self._run, name="scheduler-batch")
        self._thread.start()

    def submit(self, function, /, *args, **kwargs) -> Future:
        """Queue one call for the next batch and return its future."""
        future: Future = Future()
        self._queue.put((function, args, kwargs, future))
        return future

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        """Finish queued calls, then stop the batch thread."""
        self._queue.put(self._STOP)
        if wait:
            self._thread.join()

    def _next(self, timeout: float | None):
        """Return the next queued call, None when none arrives, or the stop marker."""
        try:
            if timeout is None:
                return self._queue.get()
            if timeout <= 0:
                return self._queue.get_nowait()
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def _run(self) -> None:
        stopping = False
        while True:
            pending, self._carry = self._carry, []
            if not pending:
                # After the stop marker, finish what is queued without waiting.
                item = self._next(0.0 if stopping else None)
                if item is None:
                    return
                if item is self._STOP:
                    stopping = True
                    continue
                pending.append(item)
            deadline = time.monotonic() + self.interval
            while len(pending) < self.limit:
                item = self._next(0.0 if stopping else deadline - time.monotonic())
                if item is None:
                    break
                if item is self._STOP:
                    stopping = True
                    continue
                pending.append(item)
            self._run_batch(pending)

    def _run_batch(self, pending: list) -> None:
        # A worker sends one durable request at a time, so reordering across
        # requests cannot reorder any single worker's events.
        pending = sorted(pending, key=lambda item: _batch_rank(item[1]))
        outcomes = []
        try:
            with self.registry.connection(write=True):
                started = time.monotonic()
                for index, (function, args, kwargs, future) in enumerate(pending):
                    if index and time.monotonic() - started >= self.budget:
                        self._carry = pending[index:]
                        break
                    try:
                        outcomes.append((future, function(*args, **kwargs), None))
                    except BaseException as error:
                        outcomes.append((future, None, error))
        except BaseException as error:
            for future, _result, _error in outcomes:
                future.set_exception(error)
            return
        for future, result, error in outcomes:
            if error is None:
                future.set_result(result)
            else:
                future.set_exception(error)


class _WorkerCheckinBatcher:
    """Combine worker lease renewals without blocking socket handlers."""

    _STOP = object()

    def __init__(
        self,
        registry,
        *,
        interval: float = WORKER_CHECKIN_BATCH_SECONDS,
        limit: int = WORKER_CHECKIN_BATCH_LIMIT,
    ) -> None:
        self.registry = registry
        self.interval = interval
        self.limit = limit
        self._queue: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="scheduler-checkin-batcher")
        self._thread.start()

    def submit(self, record: dict, *, expires_at: float | None = None) -> Future:
        """Queue one check-in and return its eventual scheduler response.

        A check-in whose caller stopped waiting before its batch ran is
        answered as expired without touching the registry.
        """
        future: Future = Future()
        self._queue.put((record, future, expires_at))
        return future

    def close(self) -> None:
        """Flush accepted check-ins and stop the batch thread."""
        self._queue.put(self._STOP)
        self._thread.join()

    def _run(self) -> None:
        stopping = False
        while not stopping:
            first = self._queue.get()
            if first is self._STOP:
                break
            pending = [first]
            deadline = time.monotonic() + self.interval
            while len(pending) < self.limit:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    item = self._queue.get(timeout=remaining)
                except queue.Empty:
                    break
                if item is self._STOP:
                    stopping = True
                    break
                pending.append(item)
            now = time.time()
            live = []
            for record, future, expires_at in pending:
                if expires_at is not None and now >= expires_at:
                    future.set_result(_EXPIRED_RESPONSE)
                else:
                    live.append((record, future))
            if not live:
                continue
            records = [record for record, _future in live]
            try:
                responses = _apply_worker_checkin_batch(
                    self.registry,
                    tuple(record["payload"] for record in records),
                )
            except BaseException as error:
                responses = [
                    {"error": str(error), "error_type": type(error).__name__} for _record in records
                ]
            for (_record, future), response in zip(live, responses, strict=True):
                future.set_result(response)


def _profile_placement(registry, profile: str | None) -> tuple[str | None, str | None] | None:
    """Return the partition and account a request chose for its worker profile."""
    if not profile:
        return None
    for candidate in sorted(registry.paths.workers.glob(f"worker-*gb-{profile}.sbatch")):
        directives = {
            key: value
            for line in candidate.read_text().splitlines()
            if line.startswith("#SBATCH --") and "=" in line
            for key, value in (line.removeprefix("#SBATCH --").split("=", 1),)
        }
        return directives.get("partition"), directives.get("account")
    return None


def _current_worker_script(
    registry, *, resource_class: str, memory_gb: int, profile: str | None
) -> Path:
    """Write a worker script from the active implementation and live site settings.

    Wall time, CPUs, idle timeout, and drain time come from the site as it is now,
    so successors and expansions adopt site changes. The requesting profile keeps
    only its Slurm placement, which a run may choose for its workers.
    """
    from nro.orchestration.scheduler_implementation import bound_site_values
    from nro.orchestration.submission import _write_worker_script

    values = bound_site_values(registry.paths.control)
    placement = _profile_placement(registry, profile)
    partition, account = (
        placement
        if placement is not None
        else (values["partition"] or None, values["account"] or None)
    )
    long_cpu = resource_class == LONG_CPU_RESOURCE_CLASS
    return _write_worker_script(
        registry,
        bids_root=registry.paths.bids_root,
        partition=partition,
        account=account,
        hours=int(values["long_worker_time" if long_cpu else "worker_time"]),
        memory_gb=memory_gb,
        cpus=int(values["long_worker_cpus" if long_cpu else "worker_cpus"]),
        resource_class=resource_class,
        idle_timeout=int(values["worker_idle_timeout"]),
        drain_seconds=int(values["worker_drain_minutes"]) * 60,
    )


def _submit_current(
    registry,
    submission_ids: list[int],
    *,
    resource_class: str,
    memory_gb: int,
    profile: str | None,
    dependency: str | None = None,
    dependency_owner: str | None = None,
) -> list[str]:
    """Write a current worker script and submit each reserved intent with it."""
    from nro.orchestration.execution_cache import cache_lock

    with cache_lock(registry.paths.control):
        try:
            script = _current_worker_script(
                registry, resource_class=resource_class, memory_gb=memory_gb, profile=profile
            )
        except BaseException:
            for submission_id in submission_ids:
                registry.update_submission(submission_id, state="error")
            raise
        submitted = []
        for index, submission_id in enumerate(submission_ids):
            try:
                submitted.append(
                    _submit_reserved(
                        registry,
                        submission_id,
                        script,
                        dependency=dependency,
                        dependency_owner=dependency_owner,
                    )
                )
            except BaseException:
                # Unsubmitted reservations would otherwise hold slots until
                # the next scheduler abandons them.
                for remaining in submission_ids[index + 1 :]:
                    registry.update_submission(remaining, state="error")
                raise
        return submitted


def _submit_reserved(
    registry,
    submission_id: int,
    script: Path,
    *,
    dependency: str | None = None,
    dependency_owner: str | None = None,
) -> str:
    """Submit outside a registry transaction and finalize its reserved intent.

    The submission runs on a user's agent when agents are live, and as the
    scheduler's user otherwise.
    """
    from nro.orchestration.scheduler_implementation import validate_worker_script
    from nro.orchestration.submission_agents import SubmissionRejected, submit

    try:
        validate_worker_script(registry.paths.control, script)
        job_id = submit(script, dependency=dependency, dependency_owner=dependency_owner)
        registry.update_submission(submission_id, state="submitted", slurm_job_id=job_id)
        return job_id
    except BaseException as error:
        registry.update_submission(submission_id, state="error")
        if isinstance(error, SubmissionRejected):
            raise RuntimeError(f"Slurm rejected worker submission for {script}: {error}") from error
        raise


def _queue_pool_expansion(registry, message: dict) -> None:
    """Coalesce equivalent pool-expansion requests in durable scheduler state."""
    payload = {"profile": message.get("profile")}
    key = _CAPACITY_REQUEST_PREFIX + fingerprint(payload)
    value = json.dumps(
        {
            "payload": payload,
            "revision": f"{message['worker_id']}:{message['sequence']}",
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    with registry.connection(write=True) as db:
        db.execute(
            "INSERT INTO metadata(key,value) VALUES (?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )


def _pending_pool_expansions(registry) -> list[tuple[str, str, dict]]:
    """Return the latest durable revision of each requested pool expansion."""
    with registry.connection() as db:
        rows = db.execute(
            "SELECT key,value FROM metadata WHERE key LIKE ? ORDER BY key",
            (_CAPACITY_REQUEST_PREFIX + "%",),
        ).fetchall()
    return [
        (str(row["key"]), str(row["value"]), json.loads(row["value"])["payload"]) for row in rows
    ]


def _supply_requested_pool(registry, payload: dict) -> list[str]:
    """Supply all worker classes that currently need another allocation."""
    from nro.orchestration.scheduler_implementation import bound_site_values

    # A finished Slurm allocation must not retain a slot merely because worker
    # traffic postponed the normal maintenance pass.
    if hasattr(registry, "reconcile_scheduler_submissions"):
        reconcile_execution_allocations(registry)
    values = bound_site_values(registry.paths.control)
    tiers = memory_tiers(int(values["worker_memory"]), int(values["worker_max_memory"]))
    submitted = []
    for resource_class in SCHEDULABLE_RESOURCE_CLASSES:
        lower_memory = 0
        for memory_gb in tiers:
            reservations = registry.reserve_worker_submissions(
                request_id=None,
                resource_class=resource_class,
                memory_gb=memory_gb,
                minimum_memory_gb=lower_memory,
            )
            lower_memory = memory_gb
            if not reservations:
                continue
            submitted.extend(
                _submit_current(
                    registry,
                    [submission_id for submission_id, _token in reservations],
                    resource_class=resource_class,
                    memory_gb=memory_gb,
                    profile=payload.get("profile"),
                )
            )
            break
    return submitted


def _drain_pool_expansions(registry) -> int:
    """Fulfill coalesced expansion intents without losing concurrent revisions."""
    from nro.orchestration.submission_agents import current_broker

    broker = current_broker()
    if broker is not None and broker.retiring:
        # Keep the intents; a scheduler started by the next run fulfills them.
        return 0
    handled = 0
    while rows := _pending_pool_expansions(registry):
        for key, value, payload in rows:
            try:
                _supply_requested_pool(registry, payload)
            except BaseException as error:
                print(
                    f"WARNING: worker pool expansion failed: {type(error).__name__}: {error}",
                    flush=True,
                )
                return handled
            with registry.connection(write=True) as db:
                db.execute("DELETE FROM metadata WHERE key=? AND value=?", (key, value))
            handled += 1
    return handled


def _worker_drained(registry, worker_id: str, *, idle_only: bool = False) -> bool:
    """Return whether a worker belongs to a user who left the pool.

    With ``idle_only``, a worker that reports itself busy is not drained yet,
    so an ingestion stage that polls for shutdown can finish.
    """
    from nro.orchestration.submission_agents import current_broker

    broker = current_broker()
    if broker is None:
        return False
    if not broker.retiring and not broker.drained_users():
        return False
    with registry.connection() as db:
        row = db.execute("SELECT user_name,state FROM workers WHERE id=?", (worker_id,)).fetchone()
    if idle_only and (row is None or row[1] != "idle"):
        return False
    return broker.is_drained(row[0] if row else None)


def agent_operation(registry, message: dict) -> object:
    """Serve one submission agent poll or task report."""
    from nro.orchestration.submission_agents import current_broker

    broker = current_broker()
    if broker is None:
        raise RuntimeError("This scheduler does not accept submission agents")
    if message["action"] == "poll":
        return broker.poll(
            user=str(message["user"]), token=str(message["token"]), job_id=str(message["job_id"])
        )
    if message["action"] == "report":
        broker.report(
            user=str(message["user"]),
            token=str(message["token"]),
            task_id=str(message["task_id"]),
            result=dict(message["result"]),
        )
        return None
    raise ValueError("Unknown agent operation")


def worker_operation(registry, message: dict) -> object:
    """Apply one ordered worker event and return its acknowledgement or assignment."""
    action = message["action"]
    _validate_worker_event(registry, message, registering=action == "register")
    result = _apply_worker_operation(registry, message)
    _commit_worker_event(registry, message)
    return result


def _installed_source_digest(control: Path) -> str | None:
    """Return the installed release's digest when this scheduler runs it."""
    from nro.orchestration.scheduler_implementation import implementation_path

    path = implementation_path(control)
    try:
        stat = path.stat()
        key = (str(path), stat.st_mtime_ns, stat.st_size)
        if _INSTALLED_DIGEST[0] != key:
            _INSTALLED_DIGEST[:] = [key, json.loads(path.read_text())["source_digest"]]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    digest = _INSTALLED_DIGEST[1]
    return digest if os.environ.get("NRO_EXECUTION_SOURCE_DIGEST") == digest else None


_INSTALLED_DIGEST: list = [None, None]


def _worker_upgrade(registry, message: dict) -> object | None:
    """Answer a claim from a worker shell running another release.

    Returns the claim result for an outdated shell, or None to claim normally.
    A shell that understands the ``upgrade`` result re-executes into the
    installed release; an older one gets no work and exits when idle.
    """
    from nro.orchestration.worker_protocol import UPGRADE, WORKER_PROTOCOL

    version = int(message.get("worker_protocol") or 0)
    installed = _installed_source_digest(registry.paths.control)
    outdated = version < WORKER_PROTOCOL or (
        installed is not None
        and message.get("source_digest") is not None
        and message["source_digest"] != installed
    )
    if not outdated:
        return None
    if message["action"] != "claim_ingestion":
        if registry.current_worker_assignment(str(message["worker_id"])) is not None:
            return None
    return UPGRADE if version >= 1 else _NO_CLAIM


_NO_CLAIM = object()


def _apply_worker_operation(registry, message: dict) -> object:
    """Apply one worker operation after fencing and before sequence publication."""
    from nro.orchestration.worker_protocol import CLAIM_ACTIONS, accepted

    action = message["action"]
    worker_id = str(message["worker_id"])
    version = int(message.get("worker_protocol") or 0)
    if not accepted(version):
        raise ValueError(f"Unsupported worker protocol {version}; the worker must be restarted")
    if action in CLAIM_ACTIONS and _worker_drained(registry, worker_id):
        # The worker's user left the pool: finish the current attempt, claim
        # nothing new, and exit at the next idle check.
        return None
    if action == "shutdown_requested" and _worker_drained(registry, worker_id, idle_only=True):
        return True
    if action in CLAIM_ACTIONS:
        upgrade = _worker_upgrade(registry, message)
        if upgrade is not None:
            return None if upgrade is _NO_CLAIM else upgrade
    if action == "register":
        registry.register_worker(
            worker_id,
            resource_class=message["resource_class"],
            memory_gb=int(message["memory_gb"]),
            slurm_job_id=message.get("slurm_job_id"),
            user_name=str(message["user_name"]),
            hostname=str(message["hostname"]),
            pid=int(message["pid"]),
        )
        return None
    if action == "heartbeat":
        registry.heartbeat_worker(worker_id, state=message["state"])
        return None
    if action == "check_in":
        return registry.worker_checkin(
            worker_id,
            state=message["state"],
            attempt_id=(
                int(message["attempt_id"]) if message.get("attempt_id") is not None else None
            ),
        )
    if action == "shutdown_requested":
        return registry.worker_shutdown_requested(worker_id)
    if action == "submission_running":
        registry.mark_submission_running(message.get("slurm_job_id", ""))
        return None
    if action == "submission_complete":
        registry.mark_submission_complete(message.get("slurm_job_id"))
        return None
    if action == "claim":
        envelope = registry.current_worker_assignment(worker_id)
        if envelope is None:
            envelope = registry.claim_ready_work_item(
                worker_id,
                tuple(message["resource_classes"]),
                memory_gb=int(message["memory_gb"]),
            )
        return None if envelope is None else envelope.as_dict()
    if action == "claim_resource_step":
        envelope = registry.current_worker_assignment(worker_id)
        if envelope is None:
            envelope = registry.claim_resource_step(
                worker_id,
                resource_class=str(message["resource_class"]),
                memory_gb=int(message["memory_gb"]),
            )
        return None if envelope is None else envelope.as_dict()
    if action == "defer_resource_step":
        return registry.defer_resource_step(
            int(message["attempt_id"]),
            step_id=str(message["step_id"]),
            resource_class=str(message["resource_class"]),
            memory_gb=int(message["memory_gb"]),
        )
    if action == "finish_resource_step":
        registry.finish_resource_step(
            int(message["task_id"]),
            int(message["attempt_id"]),
            state=str(message["state"]),
            error_type=message.get("error_type"),
            error_message=message.get("error_message"),
        )
        return None
    if action == "claim_ingestion":
        from nro.bidsify.index import IngestionIndex

        return IngestionIndex(registry).claim(worker_id, int(message["memory_gb"]))
    if action == "finish_ingestion":
        from nro.bidsify.store import IngestionStore

        IngestionStore(registry, branch=message["branch"]).finish(
            message["request_id"],
            worker_id,
            state=message["state"],
            changes=message.get("changes"),
        )
        return None
    if action == "attempt_cancel_requested":
        return registry.attempt_cancel_requested(int(message["attempt_id"]))
    if action == "attempt_process":
        registry.record_attempt_process(
            int(message["attempt_id"]), int(message["process_group_id"])
        )
        return None
    if action == "finish_attempt":
        registry.finish_attempt(
            int(message["attempt_id"]),
            state=message["state"],
            error_type=message.get("error_type"),
            error_message=message.get("error_message"),
        )
        return None
    if action == "record_oom":
        return registry.record_oom(int(message["attempt_id"]), message=message["message"])
    if action == "cancel_failed_descendants":
        return registry.cancel_attempts_downstream_of_failure(int(message["work_item_id"]))
    if action == "runner_graph_signature":
        from nro.orchestration.worker import _runner_graph_signature

        return _runner_graph_signature(registry, int(message["work_item_id"]))
    if action == "attempt_summary":
        with registry.connection() as db:
            row = db.execute(
                "SELECT state,error_message FROM attempts WHERE id=?",
                (int(message["attempt_id"]),),
            ).fetchone()
        if row is None:
            return "attempt record missing"
        return f"attempt state={row['state']}" + (
            f"; error={row['error_message']}" if row["error_message"] else ""
        )
    if action == "record_completion":
        from nro.orchestration.completion import record_completion

        return record_completion(
            registry,
            work_item_id=int(message["work_item_id"]),
            attempt_id=int(message["attempt_id"]),
            outputs=tuple(Path(path) for path in message["outputs"]),
        )
    if action == "required_memory":
        return registry.required_memory_above(
            int(message["memory_gb"]),
            resource_classes=tuple(message.get("resource_classes", ())),
        )
    if action == "request_capacity":
        memory = int(message["memory_gb"])
        kind = message["kind"]
        resource_class = str(message["resource_class"])
        if kind == "successor":
            if _worker_drained(registry, worker_id):
                return None
            reservation = registry.reserve_worker_successor(
                worker_id=worker_id, resource_class=resource_class, memory_gb=memory
            )
            if reservation is None:
                return None
            with registry.connection() as db:
                row = db.execute(
                    "SELECT slurm_job_id,user_name FROM workers WHERE id=?", (worker_id,)
                ).fetchone()
            return _submit_current(
                registry,
                [reservation[0]],
                resource_class=resource_class,
                memory_gb=memory,
                profile=message.get("profile"),
                dependency=row[0] if row else None,
                dependency_owner=row[1] if row else None,
            )[0]
        if kind == "adaptive":
            reservation = registry.reserve_adaptive_worker(
                resource_class=resource_class, memory_gb=memory
            )
            if reservation is None:
                return None
            return _submit_current(
                registry,
                [reservation[0]],
                resource_class=resource_class,
                memory_gb=memory,
                profile=message.get("profile"),
            )[0]
        if kind == "expand":
            _queue_pool_expansion(registry, message)
            return None
        raise ValueError("Unknown capacity request")
    if action == "close":
        registry.close_worker(worker_id, state=message["state"])
        return None
    if action == "cleanup_cache":
        from nro.orchestration.execution_cache import cleanup_cache

        cleanup_cache(registry)
        return None
    raise ValueError("Unknown worker operation")


def dispatch(registry, message: dict, *, values: dict, message_id: str) -> object:
    """Apply one validated command through the service's registry authority."""
    global _STOP, _RELOAD
    if message["operation"] == "server_reload":
        _RELOAD = {"requested_at": time.time()}
        _PLANNING_STOP.set()
        result = {"reloading": True, "source_digest": _running_source_digest()}
    elif message["operation"] == "scheduler_info":
        from nro.orchestration.branch_registry import SCHEMA_VERSION as BRANCH_SCHEMA_VERSION
        from nro.orchestration.registry_schema import SCHEMA_VERSION
        from nro.orchestration.worker_protocol import WORKER_PROTOCOL

        result = {
            "schema_version": SCHEMA_VERSION,
            "branch_schema_version": BRANCH_SCHEMA_VERSION,
            "worker_protocol": WORKER_PROTOCOL,
            "source_digest": _running_source_digest(),
            "generation": int(os.environ.get("NRO_SCHEDULER_GENERATION") or 0),
            "pid": os.getpid(),
        }
    elif message["operation"] == "server_shutdown":
        from nro.orchestration.scheduler_bus import publish_shutdown

        publish_shutdown(
            registry.paths.control,
            token=os.environ["NRO_SCHEDULER_TOKEN"],
            generation=int(os.environ["NRO_SCHEDULER_GENERATION"]),
        )
        _PLANNING_STOP.set()
        _STOP = True
        result = {"stopping": True}
    elif message["operation"] == "worker":
        result = worker_operation(registry, message)
    elif message["operation"] == "agent":
        result = agent_operation(registry, message)
    elif message["operation"] == "stop_user":
        from nro.orchestration.scheduler_handoff import scheduler_user, stop_user

        if _HANDOFF is None:
            raise RuntimeError("This scheduler cannot remove users from the pool")
        result = stop_user(
            registry,
            user=str(message["user"]),
            now=bool(message.get("now")),
            handoff=_HANDOFF,
            scheduler_user=scheduler_user(),
        )
    elif message["operation"] == "admit":
        request_id = admit(
            registry,
            message["payload"],
            checkout=Path(message["checkout"]),
            site_values=values,
            request_id=message_id,
        )
        result = {"request_id": request_id}
    elif message["operation"] == "admit_many":
        from nro.orchestration.scheduler_bus import publish_progress

        result = {
            "request_ids": admit_many(
                registry,
                message["entries"],
                checkout=Path(message["checkout"]),
                site_values=values,
                message_id=message_id,
                progress=lambda phase: publish_progress(
                    registry.paths.control,
                    message_id,
                    phase=phase,
                    completed=0,
                    total=0,
                ),
            )
        }
    elif message["operation"] == "plan_run":
        from nro.orchestration.control_paths import ControlPaths
        from nro.orchestration.execution_pins import capture_execution, capture_site
        from nro.orchestration.planning_subprocess import execute as execute_plan
        from nro.orchestration.scheduler_bus import publish_progress
        from nro.orchestration.scheduler_client import command
        from nro.orchestration.scheduler_implementation import implementation_path

        def progress(phase: str) -> None:
            publish_progress(
                registry.paths.control,
                message_id,
                phase=phase,
                completed=0,
                total=0,
            )

        request = dict(message["request"])
        execution = request.pop("execution", None)
        if (
            not isinstance(execution, dict)
            or set(execution) != {"kind", "digest", "site_values"}
            or execution["kind"] not in {"installed", "checkout"}
            or not isinstance(execution["digest"], str)
            or not isinstance(execution["site_values"], dict)
        ):
            raise ValueError("Planner request has an invalid execution source")
        checkout = Path(request["checkout"])
        endpoint = command(registry.paths.control, registry.paths.bids_root)
        if execution["kind"] == "installed":
            installed = json.loads(implementation_path(registry.paths.control).read_text())
            if checkout.resolve() != Path(installed["checkout"]).resolve():
                raise ValueError("Installed planner source belongs to another checkout")
            if execution["digest"] != endpoint.source.digest:
                raise ValueError("Installed planner source changed before scheduling")
            source = endpoint.source
            site = capture_site(
                ControlPaths(registry.paths.control).execution_sites,
                {
                    **execution["site_values"],
                    "bids": str(registry.paths.bids_root.resolve()),
                    "registry": str(registry.paths.control.resolve()),
                },
            )
        else:
            BranchStore(registry.paths.control).read().topology.registered_checkout(checkout)
            progress("Capturing branch source")
            source, site = capture_execution(
                registry.paths.control,
                registry.paths.bids_root,
                source_root=checkout,
                expected_source=execution["digest"],
                site_values=execution["site_values"],
            )
        request["source"] = {"root": str(source.root), "digest": source.digest}
        request["site"] = str(site)
        progress("Planning requested work")
        planned = execute_plan(
            request,
            stop=_PLANNING_STOP,
            threads=min(
                2,
                int(os.environ.get("SLURM_CPUS_PER_TASK") or values.get("scheduler_cpus") or 1),
            ),
        )
        required = {
            "protocol",
            "entries",
            "options",
            "projects",
            "participants",
            "work_items",
            "unavailable",
            "resumed",
        }
        if set(planned) != required or planned["protocol"] != 1:
            raise ValueError("Planner returned an unsupported admission plan")
        if not isinstance(planned["entries"], list) or not planned["entries"]:
            raise ValueError("Planner returned no admission entries")
        if not isinstance(planned["options"], dict):
            raise ValueError("Planner returned invalid supply options")
        checkout = Path(message["checkout"])
        request_ids = admit_many(
            registry,
            planned["entries"],
            checkout=checkout,
            site_values=values,
            message_id=message_id,
            progress=progress,
        )
        if execution["kind"] == "installed":
            from nro.orchestration.release_plan_check import record_planning

            record_planning(registry, request_ids, argv=request["argv"], checkout=checkout)
        progress("Reconciling worker pool")
        result = supply(
            registry,
            request_ids,
            planned["options"],
            checkout=checkout,
        )
        result.update(
            requests=request_ids,
            projects=planned["projects"],
            participants=planned["participants"],
            work_items=planned["work_items"],
            unavailable=planned["unavailable"],
            resumed=planned["resumed"],
        )
    elif message["operation"] == "supply":
        _rejoin_pool(message.get("user"))
        result = supply(
            registry,
            message["request_ids"],
            message["options"],
            checkout=Path(message["checkout"]),
        )
    elif message["operation"] == "supply_needed":
        result = supply_needed(
            registry,
            message["request_ids"],
            message["options"],
            checkout=Path(message["checkout"]),
        )
    elif message["operation"] == "status":
        result = status(
            registry,
            checkout=Path(message["checkout"]),
            mode=message["mode"],
            work_item_ids=message.get("work_item_ids"),
        )
    elif message["operation"] == "stop":
        result = stop(registry, checkout=Path(message["checkout"]), selection=message["selection"])
    elif message["operation"] in {
        "concurrency",
        "gpu_concurrency",
        "settings",
        "stop_workers",
    }:
        result = pool_operation(
            registry,
            checkout=Path(message["checkout"]),
            operation=message["operation"],
            concurrency=message.get("concurrency"),
        )
    elif message["operation"] == "environment_idle":
        result = require_environment_idle(
            registry,
            checkout=Path(message["checkout"]),
            environment=Path(message["environment"]),
        )
    elif message["operation"] == "installation_activity":
        result = installation_activity(registry, checkout=Path(message["checkout"]))
    elif message["operation"] == "installation_prepare":
        result = installation_prepare(
            registry,
            checkout=Path(message["checkout"]),
            action=message["action"],
        )
    elif message["operation"] == "installation_progress":
        result = installation_progress(registry, checkout=Path(message["checkout"]))
    elif message["operation"] == "purge_snapshot":
        from nro.orchestration.branch_purge import snapshot

        result = snapshot(
            registry,
            checkout=Path(message["checkout"]),
            site_values=values,
            include_scientific_inputs=bool(message.get("include_scientific_inputs", False)),
            work_item_ids={int(value) for value in message["work_item_ids"]}
            if message.get("work_item_ids") is not None
            else None,
            participants=message.get("participants"),
            selection_only=bool(message.get("selection_only", False)),
        )
    elif message["operation"] == "purge":
        from nro.orchestration.branch_purge import purge
        from nro.orchestration.scheduler_bus import publish_progress

        result = purge(
            registry,
            checkout=Path(message["checkout"]),
            site_values=values,
            plan=message["plan"],
            logs_only=message["logs_only"],
            dry_run=message["dry_run"],
            work_only=bool(message.get("work_only", False)),
            progress=lambda phase, completed, total: publish_progress(
                registry.paths.control,
                message_id,
                phase=phase,
                completed=completed,
                total=total,
            ),
        )
    elif message["operation"] == "gc":
        from nro.orchestration.garbage_collection import collect
        from nro.orchestration.scheduler_bus import publish_progress

        result = collect(
            registry,
            checkout=Path(message["checkout"]),
            site_values=values,
            selection=message["selection"],
            dry_run=message["dry_run"],
            approved=message["approved"],
            progress=lambda phase, completed, total: publish_progress(
                registry.paths.control,
                message_id,
                phase=phase,
                completed=completed,
                total=total,
            ),
        )
    elif message["operation"] == "hotfix":
        from nro.orchestration.hotfixes import apply

        report = apply(
            registry,
            identifier=str(message["identifier"]),
            projects=tuple(map(str, message["projects"])),
            execute=bool(message["execute"]),
        )
        result = {
            "identifier": report.identifier,
            "summary": report.summary,
            "projects": list(report.projects),
            "paths": list(map(str, report.paths)),
            "records": report.records,
            "applied": report.applied,
        }
    elif message["operation"] == "freshen":
        from nro.orchestration.freshen import execute, preview

        arguments = {
            "checkout": Path(message["checkout"]),
            "site_values": values,
            "selection": message["selection"],
        }
        result = (
            execute(registry, approved=message["approved"], **arguments)
            if message["execute"]
            else preview(registry, **arguments)
        )
    elif message["operation"] == "cache":
        BranchStore(registry.paths.control).read().topology.registered_checkout(
            Path(message["checkout"])
        )
        from nro.orchestration.execution_cache import collect_cache

        collection = collect_cache(
            registry,
            dry_run=message["dry_run"],
            service=message.get("service"),
            approved=None if message["approved"] is None else tuple(map(Path, message["approved"])),
        )
        result = dict(
            paths=list(map(str, collection.paths)),
            retained=list(map(str, collection.retained)),
            reason=collection.reason,
        )
    elif message["operation"] == "repair_prepare":
        from nro.orchestration.branch_repair import prepare

        result = prepare(
            registry,
            checkout=Path(message["checkout"]),
            reservation=message.get("reservation"),
            allow_stop=message.get("allow_stop", False),
        )
    elif message["operation"] == "repair_finish":
        from nro.orchestration.branch_repair import finish

        result = finish(
            registry,
            checkout=Path(message["checkout"]),
            reservation=message["reservation"],
            workflows=message["workflows"],
        )
    elif message["operation"] == "promotion_preview":
        from nro.orchestration.promotion import preview

        result = preview(
            registry,
            checkout=Path(message["checkout"]),
            source=message["source"],
            requests=message["requests"],
            pr=message["pr"],
            attest=message["attest"],
        )
    elif message["operation"] == "promotion_publish":
        from nro.orchestration.promotion import publish

        result = publish(
            registry,
            checkout=Path(message["checkout"]),
            report=message["report"],
            replace=message["replace"],
            attest=message["attest"],
        )
    elif message["operation"] == "publish":
        topology = BranchStore(registry.paths.control).read().topology
        name = topology.registered_checkout(Path(message["checkout"]))
        with registry.connection() as db:
            require_request_owner(
                db,
                (message["request"],),
                topology.records[name].registry_id,
                purpose="Publication",
            )
        destination = Path(message["destination"]).expanduser().resolve()
        if any(
            destination.is_relative_to(Path(values[key]).resolve())
            for key in ("bids", "work", "development", "registry")
        ):
            raise ValueError(
                "Standalone publication must be outside managed data and control stores"
            )
        from nro.orchestration.publish import publish

        result = {
            "destination": str(
                publish(
                    registry,
                    request_id=message["request"],
                    destination=destination,
                    validate=message["validate"],
                    compiled=True,
                )
            )
        }
    elif message["operation"] == "branch_update":
        from nro.orchestration.branch_operations import update

        result = update(
            registry,
            checkout=Path(message["checkout"]),
            branch=message["branch"],
            action=message["action"],
            revision=message["revision"],
            parent=message.get("parent"),
        )
    elif message["operation"] == "project_rename":
        from nro.orchestration.maintenance_preparations import discard, load, retain
        from nro.orchestration.project_rename import (
            _prepare_rename,
            decode_preparation,
            encode_preparation,
            execute,
        )
        from nro.orchestration.scheduler_bus import publish_progress

        def rename_progress(phase: str) -> None:
            publish_progress(
                registry.paths.control,
                message_id,
                phase=phase,
                completed=0,
                total=0,
            )

        if message["execute"]:
            token = message["preparation"]
            prepared = decode_preparation(
                load(registry.paths.control, kind="project_rename", token=token)
            )
            result = execute(
                registry,
                checkout=Path(message["checkout"]),
                values=values,
                old=message["old"],
                new=message["new"],
                prepared=prepared,
                progress=rename_progress,
            )
            discard(registry.paths.control, kind="project_rename", token=token)
        else:
            prepared = _prepare_rename(
                registry,
                checkout=Path(message["checkout"]),
                values=values,
                old=message["old"],
                new=message["new"],
                progress=rename_progress,
            )
            result = dict(prepared.report)
            scope = fingerprint({"old": message["old"], "new": message["new"]})
            result["preparation"] = retain(
                registry.paths.control,
                kind="project_rename",
                scope=scope,
                payload=encode_preparation(prepared),
            )
            result["executed"] = False
    elif message["operation"] == "dataset_migration":
        from nro.orchestration.maintenance_preparations import discard, load, retain
        from nro.orchestration.provenance_migration import (
            decode_preparation,
            encode_preparation,
            migrate_dataset,
        )
        from nro.orchestration.scheduler_bus import publish_progress

        def migration_progress(phase: str) -> None:
            publish_progress(
                registry.paths.control,
                message_id,
                phase=phase,
                completed=0,
                total=0,
            )

        if message["execute"]:
            token = message["preparation"]
            prepared = decode_preparation(
                load(registry.paths.control, kind="dataset_migration", token=token)
            )
            report = migrate_dataset(
                registry,
                projects=message["projects"],
                execute=True,
                version=str(message["version"]),
                site_values=values,
                prepared=prepared,
                progress=migration_progress,
            )
            discard(registry.paths.control, kind="dataset_migration", token=token)
            preparation_token = None
        else:
            prepared = migrate_dataset(
                registry,
                projects=message["projects"],
                execute=False,
                version=str(message["version"]),
                site_values=values,
                retain_preparation=True,
                progress=migration_progress,
            )
            report = prepared.report
            scope = fingerprint(
                {
                    "projects": sorted(set(message["projects"])),
                    "version": str(message["version"]),
                }
            )
            preparation_token = retain(
                registry.paths.control,
                kind="dataset_migration",
                scope=scope,
                payload=encode_preparation(prepared),
            )
        result = {
            "scanned": report.scanned,
            "changed": [str(path) for path in report.changed],
            "contracts": report.contracts,
            "templates": [str(path) for path in report.templates],
            "source_links": [str(path) for path in report.source_links],
            "errors": list(report.errors),
            "recovery": [str(path) for path in report.recovery],
        }
        if preparation_token is not None:
            result["preparation"] = preparation_token
    elif message["operation"] == "preparation_cancel":
        from nro.orchestration.maintenance_preparations import discard

        discard(
            registry.paths.control,
            kind=message["kind"],
            token=message["preparation"],
        )
        result = {"cancelled": True}
    else:
        raise ValueError("Unsupported scheduler operation")
    return result


def _message_response(record: dict, *, values: dict) -> dict:
    """Execute one validated scheduler request and encode its result."""
    from nro.orchestration.registry import Registry
    from nro.orchestration.scheduler_requests import RetryableSchedulerRequest

    operation_registry = Registry.for_project(
        record["payload"].get("project", ""),
        bids_root=values["bids"],
        registry_path=values["registry"],
    )
    try:
        response = {
            "result": dispatch(
                operation_registry,
                record["payload"],
                values=values,
                message_id=record["id"],
            )
        }
    except RegistryLockTimeout:
        raise
    except RetryableSchedulerRequest:
        raise
    except (ValueError, RuntimeError, OSError, KeyError, TypeError, sqlite3.Error) as error:
        # The client sees only the message. Keep the traceback in the controller log.
        operation = record["payload"].get("operation", "unknown")
        print(
            f"Scheduler request {record['id']} ({operation}) failed:\n{traceback.format_exc()}",
            end="",
            flush=True,
        )
        response = {"error": str(error), "error_type": type(error).__name__}
    return response


def _quiet_message(record: dict) -> bool:
    payload = record["payload"]
    if payload.get("operation") == "agent" and payload.get("action") == "poll":
        return True
    return payload.get("operation") == "worker" and payload.get("action") in {
        "check_in",
        "heartbeat",
        "shutdown_requested",
        "attempt_cancel_requested",
        "required_memory",
    }


_MAINTENANCE_OPERATIONS = {
    "cache",
    "gc",
    "hotfix",
    "freshen",
    "promotion_publish",
    "publish",
    "purge",
    "project_rename",
    "dataset_migration",
    "preparation_cancel",
    "repair_finish",
    "repair_prepare",
    "status",
}


def _executor_for(
    record: dict,
    executors: dict[str, ThreadPoolExecutor],
    *,
    durable: bool = True,
) -> ThreadPoolExecutor:
    """Route worker traffic away from long user maintenance operations."""
    operation = record["payload"].get("operation")
    if operation == "worker":
        if durable and record["payload"].get("action") == "record_completion":
            return executors["completion"]
        if durable and "batch" in executors and _batched_worker_request(record["payload"]):
            return executors["batch"]
        return executors["worker" if durable else "poll"]
    if operation == "plan_run":
        return executors["planner"]
    if operation in _MAINTENANCE_OPERATIONS:
        return executors["maintenance"]
    return executors["command"]


def _submit_durable(record: dict, coordinator, executor, changed: _ActivitySignal) -> dict:
    """Submit one durable request, preserving its identity through lock contention."""
    try:
        future = coordinator.submit(record, executor)
    except RegistryLockTimeout:
        return {"pending": record["id"]}
    if not _quiet_message(record):
        future.add_done_callback(lambda _future: changed.set())
    try:
        return future.result(timeout=0.05)
    except (FutureTimeout, RegistryLockTimeout):
        return {"pending": record["id"]}


def _send_connection_response(connection: socket.socket, response: dict) -> None:
    """Send one response and release its connection."""
    from nro.orchestration.scheduler_rpc import send

    with connection:
        try:
            send(connection, response)
        except (ConnectionError, OSError):
            pass


def _complete_connection(
    connection: socket.socket,
    future: Future,
    *,
    record: dict,
    changed: _ActivitySignal,
) -> None:
    """Translate an asynchronous operation result into one RPC response."""
    try:
        response = future.result()
    except BaseException as error:
        response = {"error": str(error), "error_type": type(error).__name__}
    if not _quiet_message(record):
        changed.set()
    _send_connection_response(connection, response)


def _nondurable_response(registry, record: dict, *, values: dict, expires_at: float | None) -> dict:
    """Serve one non-durable request unless its caller has stopped waiting."""
    if expires_at is not None and time.time() >= expires_at:
        return _EXPIRED_RESPONSE
    payload = record["payload"]
    if payload.get("operation") == "worker" and payload.get("action") in {"heartbeat", "check_in"}:
        return _apply_worker_checkin_batch(registry, (payload,))[0]
    return _message_response(record, values=values)


def _dispatch_connection(
    connection: socket.socket,
    record: dict,
    durable: bool,
    registry,
    *,
    values: dict,
    coordinator,
    executors: dict[str, ThreadPoolExecutor],
    checkins: _WorkerCheckinBatcher,
    changed: _ActivitySignal,
    expires_at: float | None = None,
) -> None:
    """Schedule validated work without retaining an ingress thread."""
    try:
        executor = _executor_for(record, executors, durable=durable)
        payload = record["payload"]
        batched_poll = (
            not durable
            and "batch" in executors
            and payload.get("operation") == "worker"
            and payload.get("action") in _BATCHED_WORKER_POLLS
        )
        if batched_poll:
            future = executors["batch"].submit(
                _nondurable_response,
                registry,
                record,
                values=values,
                expires_at=expires_at,
            )
        elif (
            not durable
            and payload.get("operation") == "worker"
            and payload.get("action") in {"heartbeat", "check_in"}
        ):
            future = checkins.submit(record, expires_at=expires_at)
        elif durable:
            response = _submit_durable(record, coordinator, executor, changed)
            if "pending" not in response and not _quiet_message(record):
                changed.set()
            _send_connection_response(connection, response)
            return
        else:
            future = executor.submit(
                _nondurable_response,
                registry,
                record,
                values=values,
                expires_at=expires_at,
            )
        future.add_done_callback(
            lambda completed: _complete_connection(
                connection,
                completed,
                record=record,
                changed=changed,
            )
        )
    except BaseException as error:
        _send_connection_response(
            connection,
            {"error": str(error), "error_type": type(error).__name__},
        )


def _handle_connection(
    connection: socket.socket,
    registry,
    *,
    values: dict,
    token: str,
    coordinator,
    executors: dict[str, ThreadPoolExecutor],
    ingress: dict[str, ThreadPoolExecutor],
    checkins: _WorkerCheckinBatcher,
    changed: _ActivitySignal,
    request_activity: _ActivitySignal,
) -> None:
    """Parse one connection and hand it to an isolated ingress pool."""
    from nro.orchestration.scheduler_rpc import receive, validate_request

    connection.settimeout(60.0)
    try:
        envelope = receive(connection)
        record, durable = validate_request(envelope, token=token)
        if not _quiet_message(record):
            request_activity.set()
        pool = ingress["worker" if record["payload"].get("operation") == "worker" else "command"]
        pool.submit(
            _dispatch_connection,
            connection,
            record,
            durable,
            registry,
            values=values,
            coordinator=coordinator,
            executors=executors,
            checkins=checkins,
            changed=changed,
            expires_at=envelope.get("expires_at"),
        )
    except BaseException as error:
        _send_connection_response(
            connection,
            {"error": str(error), "error_type": type(error).__name__},
        )


def _accept_connections(
    listener: socket.socket,
    readers: ThreadPoolExecutor,
    registry,
    **options,
) -> int:
    """Drain ready connections without executing their requests inline."""
    accepted = 0
    while True:
        try:
            connection, _peer = listener.accept()
        except BlockingIOError:
            return accepted
        readers.submit(_handle_connection, connection, registry, **options)
        accepted += 1


def _listen(
    listener: socket.socket,
    readers: ThreadPoolExecutor,
    registry,
    *,
    stop_event: threading.Event,
    **options,
) -> None:
    """Accept connections independently of maintenance and snapshot work."""
    while not stop_event.is_set():
        accepted = _accept_connections(listener, readers, registry, **options)
        stop_event.wait(0.02 if accepted else 0.1)


SLOW_SNAPSHOT_SECONDS = 10.0
MEMORY_REPORT_SECONDS = 600.0
SESSION_REPORT_SECONDS = 5.0


def _branch_reports(registry) -> dict[str, dict]:
    """Build one cached report for every active branch with an attached checkout."""
    reports = {}
    phases = []
    started = time.monotonic()
    topology = BranchStore(registry.paths.control).read().topology
    current_rows = registry.work_item_status_snapshot(read_only=True)
    phases.append(("rows", time.monotonic() - started))
    current_dependencies = registry.work_item_dependencies(read_only=True)
    phases.append(("dependencies", time.monotonic() - started - sum(t for _, t in phases)))
    for name, record in topology.records.items():
        if record.retired or not record.checkouts:
            continue
        branch_started = time.monotonic()
        reports[name] = status(
            registry,
            checkout=record.checkouts[0],
            mode="cached",
            current_rows=current_rows,
            current_dependencies=current_dependencies,
        )
        phases.append((name, time.monotonic() - branch_started))
    total = time.monotonic() - started
    if total >= SLOW_SNAPSHOT_SECONDS:
        detail = ", ".join(f"{name} {seconds:.1f}s" for name, seconds in phases)
        print(
            f"Slow status snapshot: {total:.1f}s ({detail}); {memory_summary()}",
            flush=True,
        )
    return reports


def publish_status_snapshot(registry, *, generation: int, active: bool) -> None:
    """Publish the complete cached read model without exposing SQLite to readers."""
    from nro.orchestration.registry import utcnow
    from nro.orchestration.scheduler_bus import PROTOCOL, publish_snapshot

    recent_worker_cutoff = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
    with registry.connection() as db:
        workers = [
            dict(row)
            for row in db.execute(
                """SELECT w.id,w.state,w.resource_class,w.memory_gb,w.slurm_job_id,
                          w.updated_at,w.user_name,w.hostname,w.pid,w.started_at,
                          (SELECT COUNT(*) FROM attempts a
                           WHERE a.worker_id=w.id AND a.state='running') AS attempts
                   FROM workers w
                   WHERE w.state IN ('idle','running','draining','shutdown_requested')
                      OR w.updated_at >= ?""",
                (recent_worker_cutoff,),
            )
        ]
        submissions = [
            dict(row)
            for row in db.execute(
                "SELECT id,state,slurm_job_id,memory_gb,resource_class,submitted_at "
                "FROM scheduler_submissions "
                "WHERE state IN ('prepared','submitted','running','cancel_requested')"
            )
        ]
    publish_snapshot(
        registry.paths.control,
        {
            "protocol": PROTOCOL,
            "generation": generation,
            "published_at": utcnow(),
            "service_active": active,
            "workers": workers,
            "submissions": submissions,
            "branches": _branch_reports(registry),
        },
    )


def _registry_busy(registry) -> bool:
    """Return whether active execution requires the service to remain available."""
    with registry.connection() as db:
        queries = (
            "SELECT 1 FROM scheduler_requests WHERE state IN ('pending','running') LIMIT 1",
            "SELECT 1 FROM attempts WHERE state IN ('queued','running','cancel_requested') LIMIT 1",
            "SELECT 1 FROM workers WHERE state IN ('idle','running','draining','shutdown_requested') LIMIT 1",
            "SELECT 1 FROM scheduler_submissions WHERE state IN ('prepared','submitted','running','cancel_requested') LIMIT 1",
            "SELECT 1 FROM metadata WHERE key LIKE 'capacity_request:%' LIMIT 1",
        )
        return any(db.execute(query).fetchone() for query in queries)


def _idle_at_renewal(registry) -> bool:
    """Return whether the scheduler should exit at renewal instead of renewing.

    A successor starts its idle grace period from zero, so renewing an idle
    scheduler would keep the chain running indefinitely.
    """
    return not _registry_busy(registry)


def _background_ready(coordinator, *, last_request_activity: float, now: float) -> bool:
    """Return whether low-priority registry work may run without delaying a request."""
    return (
        not coordinator.has_inflight() and now - last_request_activity >= BACKGROUND_QUIET_SECONDS
    )


def _snapshot_ready(
    coordinator,
    *,
    last_request_activity: float,
    last_snapshot: float,
    now: float,
) -> bool:
    """Allow a pending snapshot after quiet time or its maximum age."""
    return (
        not coordinator.has_inflight() and now - last_request_activity >= BACKGROUND_QUIET_SECONDS
    ) or now - last_snapshot >= STATUS_MAX_STALENESS_SECONDS


def _replan_for_release(registry, control: Path, launch_token: str) -> None:
    """Replan active work for this scheduler's release before granting claims.

    Startup holds the launch claim and has not published a lease, so clients
    wait and no claim can be granted during the pass. A failed pass is logged
    and startup continues: periodic maintenance still assesses active attempts,
    and the next startup retries the pass.
    """
    from nro.orchestration.release_replanning import replan_for_release
    from nro.orchestration.scheduler_bus import publish_startup_progress

    digest = os.environ.get("NRO_EXECUTION_SOURCE_DIGEST")
    if not digest:
        from nro.orchestration.artifact_resolution import fingerprint_canonicalization

        digest = fingerprint_canonicalization()
    try:
        result = replan_for_release(
            registry,
            source_digest=digest,
            progress=lambda message: publish_startup_progress(control, launch_token, message),
        )
    except Exception as error:  # noqa: BLE001 - replanning must not block startup.
        print(
            f"Release replanning failed ({type(error).__name__}: {error}); "
            "periodic maintenance will assess active attempts",
            flush=True,
        )
        return
    if not result["skipped"]:
        print(
            f"Replanned {result['assessed']:,} active work item(s) for this release; "
            f"cancelled {result['changed']:,} attempt(s) with changed contracts and "
            f"{result['cancelled']:,} downstream of them",
            flush=True,
        )


def _start_plan_checks(registry, executor, signals) -> None:
    """Check requests held for a new release in the background.

    Each finished check wakes the scheduler, so released demand reaches the
    worker pool without waiting for the next poll.
    """
    from nro.orchestration.release_plan_check import pending_requests, run_pending_checks
    from nro.orchestration.scheduler_client import command

    if not pending_requests(registry):
        return
    try:
        # The checks run the bound snapshot, which a checkout moved ahead of
        # installation does not change.
        endpoint = command(
            registry.paths.control, registry.paths.bids_root, allow_changed_checkout=True
        )
    except ValueError as error:
        print(f"Cannot check held requests against this release: {error}", flush=True)
        return

    def wake() -> None:
        for signal_ in signals:
            signal_.set()

    def run() -> None:
        try:
            outcomes = run_pending_checks(
                registry,
                source=endpoint.source,
                python=endpoint.python,
                on_change=wake,
                stop=_PLANNING_STOP,
            )
        except Exception as error:  # noqa: BLE001 - checks retry at the next startup.
            print(f"Release plan checks stopped: {type(error).__name__}: {error}", flush=True)
            return
        for outcome in outcomes:
            if "error" in outcome:
                print(f"Request {outcome['request']} stays held: {outcome['error']}", flush=True)
            elif not outcome.get("skipped"):
                print(
                    f"Request {outcome['request']} checked against this release: "
                    f"{outcome['released']:,} released, {outcome['dropped']:,} cancelled",
                    flush=True,
                )

    executor.submit(run)


def serve(
    *,
    launch_token: str,
    bids_root: Path,
    idle_grace: float = DEFAULT_IDLE_GRACE_SECONDS,
) -> int:
    """Own scheduler access until all durable work has remained quiescent."""
    from nro.orchestration.registry import Registry
    from nro.orchestration.scheduler_bus import (
        activate,
        collect_transport_garbage,
        deactivate,
        publish_active,
        publish_startup_error,
        publish_startup_progress,
    )
    from nro.orchestration.scheduler_implementation import require_worker_source
    from nro.orchestration.scheduler_requests import RequestCoordinator, prepare
    from nro.site.configuration import settings

    global _STOP, _RELOAD, _HANDOFF_TARGET
    _STOP = False
    _RELOAD = None
    _HANDOFF_TARGET = None
    _PLANNING_STOP.clear()
    _install_diagnostics()
    values = settings()[0]
    control = Path(values["registry"])
    from nro.orchestration import assessment_pool

    assessment_pool.configure(
        assessment_pool.assessment_processes(
            int(os.environ.get("SLURM_CPUS_PER_TASK") or values.get("scheduler_cpus") or 1)
        )
    )
    from nro.orchestration.scheduler_handoff import await_handoff

    await_handoff(
        control,
        launch_token,
        progress=lambda phase: publish_startup_progress(control, launch_token, phase),
    )
    publish_startup_progress(control, launch_token, "Validating scheduler implementation")
    require_worker_source(control)
    publish_startup_progress(control, launch_token, "Opening scheduler registry")
    registry = Registry.for_project("", bids_root=bids_root, registry_path=control)
    from nro.orchestration.scheduler_rpc import open_listener

    listener = open_listener()
    host = socket.getfqdn()
    port = int(listener.getsockname()[1])
    registry_session = registry.scheduler_session()
    registry_session_open = False
    migrated = False
    reload_heartbeat = (
        _ReloadHeartbeat(control, launch_token)
        if os.environ.get(RELOAD_PREVIOUS_ENV) or os.environ.get(RELOAD_RESTORING_ENV)
        else None
    )
    try:
        if reload_heartbeat is not None:
            reload_heartbeat.start()
        if os.environ.get(RELOAD_PREVIOUS_ENV):
            migrated = _migrate_for_reload(registry, control, launch_token, reload_heartbeat)
        registry_session.__enter__()
        registry_session_open = True
        publish_startup_progress(control, launch_token, "Validating scheduler registry")
        registry.initialize()
        # A stopped scheduler cannot finish reservations made between the
        # database insert and sbatch. No submission task exists yet in this
        # new process, so every remaining prepared row is abandoned.
        registry.abandon_prepared_submissions()
        if reload_heartbeat is not None:
            reload_heartbeat.phase = "Replanning active work for the new release"
        _replan_for_release(registry, control, launch_token)
        with registry.connection(write=True) as db:
            row = db.execute(
                "SELECT value FROM metadata WHERE key='scheduler_generation'"
            ).fetchone()
            generation = int(row[0]) + 1 if row else 1
            db.execute(
                "INSERT INTO metadata(key,value) VALUES ('scheduler_generation',?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (str(generation),),
            )
        if reload_heartbeat is not None:
            reload_heartbeat.stop()
        active = activate(control, launch_token, generation, host=host, port=port)
    except BaseException as error:
        if reload_heartbeat is not None:
            reload_heartbeat.stop()
        if registry_session_open:
            registry_session.__exit__(*sys.exc_info())
            registry_session_open = False
        message = f"{type(error).__name__}: {error}"
        if os.environ.get(RELOAD_PREVIOUS_ENV) and not migrated:
            # Before a migration commits the previous release can still serve.
            # After it, only this release can read the registry, so the
            # reloading lease expires and a replacement starts from the binding.
            _restore_previous_scheduler(control, launch_token, message)
        publish_startup_error(control, launch_token, message)
        if migrated:
            # Let clients start a replacement from the binding right away.
            deactivate(control, launch_token)
        raise
    os.environ.pop(RELOAD_PREVIOUS_ENV, None)
    os.environ.pop(RELOAD_RESTORING_ENV, None)
    _install_submission_broker(registry, control, launch_token, values)
    os.environ["NRO_SCHEDULER_TOKEN"] = launch_token
    os.environ["NRO_SCHEDULER_GENERATION"] = str(generation)
    signal.signal(signal.SIGTERM, _request_stop)
    signal.signal(signal.SIGINT, _request_stop)
    heartbeat_state = {"generation": generation, "job_id": active.get("job_id")}
    heartbeat_stop = threading.Event()

    def renew_lease() -> None:
        while not heartbeat_stop.wait(HEARTBEAT_SECONDS):
            try:
                publish_active(
                    control,
                    token=launch_token,
                    generation=int(heartbeat_state["generation"]),
                    job_id=heartbeat_state["job_id"],
                    host=host,
                    port=port,
                )
            except OSError as error:
                print(f"Scheduler heartbeat failed: {error}", flush=True)

    heartbeat_thread = threading.Thread(target=renew_lease, name="scheduler-heartbeat")
    executors = {
        "poll": ThreadPoolExecutor(max_workers=4, thread_name_prefix="scheduler-poll"),
        "worker": ThreadPoolExecutor(max_workers=4, thread_name_prefix="scheduler-worker"),
        "batch": _DurableBatcher(registry),
        "completion": ThreadPoolExecutor(max_workers=4, thread_name_prefix="scheduler-completion"),
        "capacity": ThreadPoolExecutor(max_workers=1, thread_name_prefix="scheduler-capacity"),
        "planner": ThreadPoolExecutor(max_workers=1, thread_name_prefix="scheduler-planner"),
        "command": ThreadPoolExecutor(max_workers=4, thread_name_prefix="scheduler-command"),
        "maintenance": ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="scheduler-maintenance"
        ),
        "reconciliation": ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="scheduler-reconciliation"
        ),
    }
    readers = ThreadPoolExecutor(max_workers=4, thread_name_prefix="scheduler-rpc-reader")
    ingress = {
        "worker": ThreadPoolExecutor(max_workers=4, thread_name_prefix="scheduler-worker-ingress"),
        "command": ThreadPoolExecutor(
            max_workers=4, thread_name_prefix="scheduler-command-ingress"
        ),
    }
    checkins = _WorkerCheckinBatcher(registry)
    changed_event = _ActivitySignal()
    capacity_event = _ActivitySignal()
    request_activity = _ActivitySignal()

    def note_agent_join(_user: str) -> None:
        # Capacity deferred while no agent was live can now be supplied.
        capacity_event.set()
        _resume_handoff()

    from nro.orchestration.submission_agents import current_broker

    if current_broker() is not None:
        current_broker().on_join = note_agent_join
    listener_stop = threading.Event()
    coordinator = RequestCoordinator(
        registry,
        lambda record: _message_response(record, values=values),
    )

    def note_completion(record: dict, future) -> None:
        try:
            future.result()
        except BaseException:
            pass
        if not _quiet_message(record):
            changed_event.set()
        payload = record["payload"]
        if (
            payload.get("operation") == "worker"
            and payload.get("action") == "request_capacity"
            and payload.get("kind") == "expand"
        ):
            capacity_event.set()

    def note_capacity_completion(future) -> None:
        try:
            future.result()
        except BaseException as error:
            print(
                f"WARNING: capacity reconciliation failed: {type(error).__name__}: {error}",
                flush=True,
            )
        changed_event.set()

    def note_rebalance_completion(future) -> None:
        try:
            moved = int(future.result())
        except BaseException as error:
            print(
                f"WARNING: worker rebalancing failed: {type(error).__name__}: {error}",
                flush=True,
            )
            return
        if moved:
            changed_event.set()

    def note_reconciliation_completion(future) -> None:
        try:
            released = int(future.result())
        except BaseException as error:
            print(
                f"WARNING: allocation reconciliation failed: {type(error).__name__}: {error}",
                flush=True,
            )
            return
        if released:
            capacity_event.set()
            changed_event.set()

    def note_maintenance_completion(future) -> None:
        try:
            cancelled = future.result()
        except RegistryLockTimeout:
            print(
                "Scheduler deferred maintenance while execution snapshots were being published",
                flush=True,
            )
            return
        except BaseException as error:
            print(
                f"WARNING: scheduler maintenance failed: {type(error).__name__}: {error}",
                flush=True,
            )
            return
        if cancelled:
            print(
                f"Scheduler cancelled {cancelled} attempt(s) with stale upstream artifacts",
                flush=True,
            )
        changed_event.set()
        capacity_event.set()

    listener_thread = threading.Thread(
        target=_listen,
        name="scheduler-listener",
        args=(listener, readers, registry),
        kwargs={
            "stop_event": listener_stop,
            "request_activity": request_activity,
            "values": values,
            "token": launch_token,
            "coordinator": coordinator,
            "executors": executors,
            "ingress": ingress,
            "checkins": checkins,
            "changed": changed_event,
        },
    )
    watchdog = _StallWatchdog(getattr(registry, "session_mutex", lambda: None)())
    idle_since = None
    last_retirement_check = time.monotonic()
    from nro.orchestration.submission_rebalance import REBALANCE_INTERVAL_SECONDS, Rebalancer

    rebalancer = (
        Rebalancer(registry, current_broker(), control=control)
        if current_broker() is not None
        else None
    )
    last_rebalance = time.monotonic()
    from nro.orchestration.scheduler_handoff import RENEWAL_FAILURE_LIMIT, RENEWAL_RETRY_SECONDS

    renewal = _renewal_schedule()
    next_renewal = renewal[0] if renewal else None
    last_memory_report = time.monotonic()
    SessionMutex.report_seconds = SESSION_REPORT_SECONDS
    print(f"Scheduler memory at startup: {memory_summary()}", flush=True)
    rebalance_future = None
    capacity_future = None
    maintenance_future = None
    reconciliation_future = None
    capacity_pending = False
    last_capacity = time.monotonic() - CAPACITY_MIN_INTERVAL_SECONDS
    snapshot_pending = True
    last_cleanup = 0.0
    last_maintenance = time.monotonic() - MAINTENANCE_INTERVAL_SECONDS
    last_reconciliation = time.monotonic() - MAINTENANCE_INTERVAL_SECONDS
    last_request_activity = time.monotonic()
    last_snapshot = time.monotonic()
    # Startup failures must reach the teardown below. Otherwise the heartbeat
    # and check-in threads keep the process alive and the scheduler looks
    # active while nothing serves requests.
    try:
        heartbeat_thread.start()
        for record in prepare(registry):
            future = coordinator.submit(record, _executor_for(record, executors))
            future.add_done_callback(
                lambda completed, item=record: note_completion(item, completed)
            )
        listener_thread.start()
        watchdog.start()
        capacity_event.set()
        _start_plan_checks(registry, executors["planner"], (capacity_event, changed_event))
        while not _STOP and _RELOAD is None:
            now = time.monotonic()
            changed = False
            handled_direct = request_activity.consume()
            if handled_direct:
                last_request_activity = now
            if now - last_cleanup >= 3600.0:
                collect_transport_garbage(control)
                last_cleanup = now
            if (
                now - last_reconciliation >= MAINTENANCE_INTERVAL_SECONDS
                and (reconciliation_future is None or reconciliation_future.done())
                and _registry_busy(registry)
            ):
                reconciliation_future = executors["reconciliation"].submit(
                    reconcile_execution_allocations, registry
                )
                reconciliation_future.add_done_callback(note_reconciliation_completion)
                last_reconciliation = now
            background_ready = _background_ready(
                coordinator,
                last_request_activity=last_request_activity,
                now=now,
            )
            if (
                background_ready
                and now - last_maintenance >= MAINTENANCE_INTERVAL_SECONDS
                and (maintenance_future is None or maintenance_future.done())
                and _registry_busy(registry)
            ):
                maintenance_future = executors["maintenance"].submit(
                    refresh_scheduler_state, registry
                )
                maintenance_future.add_done_callback(note_maintenance_completion)
                last_maintenance = time.monotonic()
            if capacity_event.consume():
                capacity_pending = True
            if (
                capacity_pending
                and (capacity_future is None or capacity_future.done())
                and now - last_capacity >= CAPACITY_MIN_INTERVAL_SECONDS
            ):
                capacity_pending = False
                last_capacity = now
                capacity_future = executors["capacity"].submit(_drain_pool_expansions, registry)
                capacity_future.add_done_callback(note_capacity_completion)
            if changed_event.consume():
                changed = True
            if changed:
                snapshot_pending = True
            if (
                snapshot_pending
                and now - last_snapshot >= STATUS_PUBLISH_INTERVAL_SECONDS
                and _snapshot_ready(
                    coordinator,
                    last_request_activity=last_request_activity,
                    last_snapshot=last_snapshot,
                    now=now,
                )
            ):
                generation += 1
                with registry.connection(write=True) as db:
                    db.execute(
                        "UPDATE metadata SET value=? WHERE key='scheduler_generation'",
                        (str(generation),),
                    )
                heartbeat_state["generation"] = generation
                publish_status_snapshot(registry, generation=generation, active=True)
                last_snapshot = time.monotonic()
                snapshot_pending = False
            if (
                rebalancer is not None
                and now - last_rebalance >= REBALANCE_INTERVAL_SECONDS
                and (capacity_future is None or capacity_future.done())
                and (rebalance_future is None or rebalance_future.done())
            ):
                # The capacity lane serializes moves with new reservations.
                last_rebalance = now
                rebalance_future = executors["capacity"].submit(rebalancer.run_pass)
                rebalance_future.add_done_callback(note_rebalance_completion)
            if now - last_memory_report >= MEMORY_REPORT_SECONDS:
                last_memory_report = now
                print(f"Scheduler memory: {memory_summary()}", flush=True)
            if now - last_retirement_check >= 10.0:
                last_retirement_check = now
                if _retirement_complete(registry):
                    print("The worker pool is empty; the retiring scheduler exits", flush=True)
                    break
                if (
                    renewal is not None
                    and next_renewal is not None
                    and now >= next_renewal
                    and now < renewal[1]
                    and _HANDOFF is not None
                    and _HANDOFF.target is None
                ):
                    if _idle_at_renewal(registry):
                        print(
                            "No work is pending at renewal; the scheduler exits "
                            "instead of submitting a successor",
                            flush=True,
                        )
                        break
                    if _HANDOFF.renewal_failures >= RENEWAL_FAILURE_LIMIT:
                        print(
                            f"WARNING: {_HANDOFF.renewal_failures} successor schedulers ended "
                            "before taking over; this scheduler stops renewing itself",
                            flush=True,
                        )
                        next_renewal = None
                    else:
                        _start_renewal(renewal[1])
                        next_renewal = now + RENEWAL_RETRY_SECONDS
            if handled_direct or _registry_busy(registry):
                idle_since = None
            elif idle_since is None:
                idle_since = time.monotonic()
            elif time.monotonic() - idle_since >= idle_grace:
                break
            watchdog.beat()
            time.sleep(0.02 if handled_direct else 0.1)
        if snapshot_pending:
            generation += 1
            with registry.connection(write=True) as db:
                db.execute(
                    "UPDATE metadata SET value=? WHERE key='scheduler_generation'",
                    (str(generation),),
                )
        publish_status_snapshot(registry, generation=generation, active=False)
        return 0
    finally:
        watchdog.stop()
        _PLANNING_STOP.set()
        heartbeat_stop.set()
        if heartbeat_thread.ident is not None:
            heartbeat_thread.join()
        reloading = _RELOAD is not None and not _STOP
        if reloading:
            from nro.orchestration.scheduler_bus import (
                RELOAD_STARTUP_GRACE_SECONDS,
                publish_reloading,
            )

            try:
                publish_reloading(
                    control,
                    token=launch_token,
                    phase="Starting the new release",
                    grace=RELOAD_STARTUP_GRACE_SECONDS,
                )
            except (OSError, RuntimeError, ValueError) as error:
                print(f"Scheduler reload abandoned: {error}", flush=True)
                reloading = False
        listener_stop.set()
        if listener_thread.ident is not None:
            listener_thread.join()
        listener.close()
        readers.shutdown(wait=True, cancel_futures=False)
        for pool in ingress.values():
            pool.shutdown(wait=True, cancel_futures=False)
        checkins.close()
        for executor in executors.values():
            executor.shutdown(wait=True, cancel_futures=False)
        assessment_pool.shutdown()
        if _HANDOFF is not None and _HANDOFF_TARGET is None:
            # A stop, idle exit, or reload keeps this claim, so a queued
            # successor would never receive it.
            _HANDOFF.cancel_renewal()
        try:
            if not reloading:
                _release_or_hand_off(control, launch_token)
        finally:
            from nro.orchestration.submission_agents import install_broker

            install_broker(None)
            if registry_session_open:
                registry_session.__exit__(*sys.exc_info())
            if not reloading:
                _RELOAD = None


def _release_or_hand_off(control: Path, launch_token: str) -> None:
    """Release the launch claim, or give it to a pending replacement controller."""
    from nro.orchestration.scheduler_bus import deactivate
    from nro.orchestration.scheduler_handoff import transfer_launch

    target = _HANDOFF_TARGET
    if target is not None:
        try:
            transfer_launch(
                control,
                from_token=launch_token,
                to_token=str(target["token"]),
                job_id=str(target["job_id"]),
            )
            return
        except (OSError, RuntimeError, ValueError) as error:
            print(f"Scheduler handoff failed: {error}", flush=True)
    # A replacement still waiting for this scheduler sees the handoff record
    # disappear and exits instead of waiting for its timeout.
    from nro.orchestration.scheduler_handoff import abandon_handoff

    abandon_handoff(control, launch_token)
    deactivate(control, launch_token)


class _ReloadHeartbeat:
    """Keep a reloading lease fresh while the re-executed scheduler starts.

    The thread writes only ``service/active.json``. It holds the lease for as
    long as startup takes, however long a migration runs, and stops before
    activation replaces the lease with a normal one.
    """

    INTERVAL_SECONDS = 5.0

    def __init__(self, control: Path, token: str) -> None:
        self.control = control
        self.token = token
        self.phase = "Starting the new release"
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="reload-heartbeat", daemon=True)

    def start(self) -> None:
        self.beat()
        self._thread.start()

    def beat(self) -> None:
        from nro.orchestration.scheduler_bus import publish_reloading

        try:
            publish_reloading(self.control, token=self.token, phase=self.phase)
        except (OSError, RuntimeError, ValueError) as error:
            print(f"Could not renew the reloading lease: {error}", flush=True)

    def stop(self) -> None:
        self._stop.set()
        if self._thread.ident is not None:
            self._thread.join()

    def _run(self) -> None:
        while not self._stop.wait(self.INTERVAL_SECONDS):
            self.beat()


def _migrate_for_reload(registry, control: Path, launch_token: str, heartbeat=None) -> bool:
    """Migrate an older registry schema before a reloaded scheduler opens it.

    Returns whether a migration committed. ``migrate_database`` is atomic, so
    a failure leaves the previous schema for the previous release.
    """
    from nro.orchestration.migration_inflight import check_inflight_attempts
    from nro.orchestration.registry_schema import SCHEMA, SCHEMA_VERSION
    from nro.orchestration.scheduler_bus import publish_startup_progress

    stored = registry.stored_schema_version()
    if stored == SCHEMA_VERSION:
        return False
    if stored > SCHEMA_VERSION or not SCHEMA.supports(stored):
        raise RuntimeError(f"A live reload cannot migrate scheduler schema {stored}")
    publish_startup_progress(control, launch_token, "Migrating scheduler registry")
    if heartbeat is not None:
        heartbeat.phase = f"Migrating scheduler schema {stored} to {SCHEMA_VERSION}"
        heartbeat.beat()
    backup = registry.migrate_schema(validate=check_inflight_attempts)
    from nro.engine.io import atomic_write_json
    from nro.orchestration.control_paths import ControlPaths

    # The installer must keep the new binding from here on.
    atomic_write_json(
        ControlPaths(control).service / f"reload-migrated-{launch_token}.json",
        {"token": launch_token, "schema": SCHEMA_VERSION, "backup": str(backup)},
    )
    print(
        f"Migrated scheduler schema {stored} to {SCHEMA_VERSION}; backup: {backup}",
        flush=True,
    )
    return True


def _running_source_digest() -> str:
    """Return the source digest this scheduler process executes."""
    digest = os.environ.get("NRO_EXECUTION_SOURCE_DIGEST")
    if digest:
        return digest
    from nro.orchestration.artifact_resolution import fingerprint_canonicalization

    return fingerprint_canonicalization()


def _reload_command(control: Path, bids_root: Path, launch_token: str) -> list[str]:
    """Build the installed release's scheduler command for this launch token."""
    from nro.orchestration.scheduler_client import command

    endpoint = command(control, bids_root, allow_changed_checkout=True)
    return list(
        endpoint.source.command(
            (
                str(endpoint.python),
                "-m",
                "nro.orchestration.scheduler_service",
                "--serve",
                "--launch-token",
                launch_token,
                "--bids-root",
                str(bids_root),
            ),
            site=endpoint.site,
        )
    )


def exec_reload(*, launch_token: str, bids_root: Path) -> None:
    """Replace this stopped scheduler with the installed release.

    The launch claim and reloading lease stay under ``launch_token``, so the
    new process activates without a new Slurm allocation. If the installed
    release cannot even be resolved, the claim is released and clients start
    a scheduler normally.
    """
    from nro.orchestration.scheduler_bus import deactivate
    from nro.site.configuration import settings

    control = Path(settings()[0]["registry"])
    previous = list(getattr(sys, "orig_argv", None) or [sys.executable, *sys.argv])
    try:
        argv = _reload_command(control, bids_root, launch_token)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Scheduler reload failed; stopping instead: {error}", flush=True)
        deactivate(control, launch_token)
        return
    environment = {
        **os.environ,
        "NRO_PROCESS_ROLE": "scheduler",
        RELOAD_PREVIOUS_ENV: json.dumps(previous),
    }
    environment.pop("NRO_EXECUTION_SOURCE_DIGEST", None)
    print(f"Reloading scheduler: {' '.join(argv)}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    try:
        os.execvpe(argv[0], argv, environment)
    except OSError as error:
        print(f"Scheduler reload failed; stopping instead: {error}", flush=True)
        deactivate(control, launch_token)


def _restore_previous_scheduler(control: Path, launch_token: str, error: str) -> None:
    """Return a failed reload to the command that was serving before it."""
    from nro.engine.io import atomic_write_json
    from nro.orchestration.control_paths import ControlPaths

    previous = json.loads(os.environ.pop(RELOAD_PREVIOUS_ENV))
    atomic_write_json(
        ControlPaths(control).service / f"reload-failed-{launch_token}.json",
        {"token": launch_token, "error": error, "created_at": time.time()},
    )
    print(f"Scheduler reload failed; restoring the previous release: {error}", flush=True)
    from nro.orchestration.scheduler_bus import RELOAD_STARTUP_GRACE_SECONDS, publish_reloading

    try:
        publish_reloading(
            control,
            token=launch_token,
            phase="Restoring the previous release",
            grace=RELOAD_STARTUP_GRACE_SECONDS,
        )
    except (OSError, RuntimeError, ValueError):
        pass
    sys.stdout.flush()
    os.execvpe(previous[0], previous, {**os.environ, RELOAD_RESTORING_ENV: "1"})


def run_once(*, launch_token: str, bids_root: Path) -> int:
    """Process one retryable stdin request under a fenced launch claim.

    The client parses stdout as the JSON response, so diagnostics printed while
    the request runs, such as slow-snapshot reports, go to stderr.
    """
    response_stream = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        return _run_once(
            launch_token=launch_token, bids_root=bids_root, response_stream=response_stream
        )


def _run_once(*, launch_token: str, bids_root: Path, response_stream) -> int:
    from nro.orchestration.registry import Registry
    from nro.orchestration.scheduler_bus import publish_startup_error, read_launch, release_launch
    from nro.orchestration.scheduler_implementation import require_worker_source
    from nro.orchestration.scheduler_requests import RequestCoordinator, prepare
    from nro.site.configuration import settings

    values = settings()[0]
    control = Path(values["registry"])
    claim = read_launch(control)
    if not claim or claim.get("token") != launch_token:
        raise RuntimeError("One-shot coordinator launch token is obsolete")
    require_worker_source(control)
    registry = Registry.for_project("", bids_root=bids_root, registry_path=control)
    registry_session = registry.scheduler_session()
    registry_session_open = False
    try:
        registry_session.__enter__()
        registry_session_open = True
        registry.initialize()
        with registry.connection(write=True) as db:
            row = db.execute(
                "SELECT value FROM metadata WHERE key='scheduler_generation'"
            ).fetchone()
            generation = int(row[0]) + 1 if row else 1
            db.execute(
                "INSERT INTO metadata(key,value) VALUES ('scheduler_generation',?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (str(generation),),
            )
        os.environ["NRO_SCHEDULER_TOKEN"] = launch_token
        os.environ["NRO_SCHEDULER_GENERATION"] = str(generation)
        envelope = json.loads(sys.stdin.read())
        from nro.orchestration.scheduler_bus import validate_message

        if not isinstance(envelope, dict) or set(envelope) != {"durable", "record"}:
            raise ValueError("Invalid one-shot scheduler request")
        durable = envelope["durable"]
        if not isinstance(durable, bool):
            raise ValueError("Invalid one-shot scheduler durability flag")
        record = validate_message(envelope["record"])
        if record["payload"].get("operation") in {
            "installation_activity",
            "installation_prepare",
            "installation_progress",
        }:
            from nro.orchestration.scheduler_requests import (
                cancel_orphaned_for_maintenance,
            )

            cancel_orphaned_for_maintenance(
                registry,
                launch_token=launch_token,
                preserve_ids=(str(record["id"]),),
            )
        coordinator = RequestCoordinator(
            registry,
            lambda item: _message_response(item, values=values),
        )
        for pending in prepare(registry):
            if pending["id"] != record["id"]:
                coordinator.run(pending)
        response = coordinator.run(record) if durable else _message_response(record, values=values)
        publish_status_snapshot(registry, generation=generation, active=False)
        print(
            json.dumps(response, separators=(",", ":"), sort_keys=True),
            file=response_stream,
            flush=True,
        )
        return 0
    except BaseException as error:
        publish_startup_error(control, launch_token, f"{type(error).__name__}: {error}")
        raise
    finally:
        try:
            if registry_session_open:
                registry_session.__exit__(*sys.exc_info())
        finally:
            release_launch(control, launch_token)


def build_parser() -> argparse.ArgumentParser:
    """Build the internal controller parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--launch-token")
    parser.add_argument("--bids-root", type=Path)
    parser.add_argument("--idle-grace", type=float, default=DEFAULT_IDLE_GRACE_SECONDS)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Run the controller, or reject the removed one-shot transport."""
    args = build_parser().parse_args(argv)
    if args.serve == args.once or not args.launch_token or args.bids_root is None:
        raise SystemExit("scheduler_service must be started through the scheduler bus")
    if args.once:
        raise SystemExit(run_once(launch_token=args.launch_token, bids_root=args.bids_root))
    status = serve(
        launch_token=args.launch_token,
        bids_root=args.bids_root,
        idle_grace=args.idle_grace,
    )
    if _RELOAD is not None and not _STOP:
        exec_reload(launch_token=args.launch_token, bids_root=args.bids_root)
    raise SystemExit(status)


if __name__ == "__main__":
    main()
