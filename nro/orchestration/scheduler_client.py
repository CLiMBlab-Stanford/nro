"""Coordinate through a live scheduler or a fenced one-shot process."""

from __future__ import annotations

import json
import os
import queue
import random
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from nro.engine.terminal import SpinnerLine
from nro.orchestration.errors import SchedulerError
from nro.orchestration.execution_cache import cache_lock
from nro.orchestration.scheduler_implementation import (
    capture_worker_implementation,
    implementation_path,
)

DEFAULT_RPC_TIMEOUT_SECONDS = 180.0
UPDATED_STATUS_TIMEOUT_SECONDS = 600.0
CONTROL_RPC_TIMEOUT_SECONDS = 60.0
MAINTENANCE_RPC_TIMEOUT_SECONDS = 900.0
PENDING_REQUEST_INITIAL_POLL_SECONDS = 0.5
PENDING_REQUEST_MAX_POLL_SECONDS = 2.0
# Each poll resends the whole record, so a large record polls less often.
LARGE_REQUEST_BYTES = 1_000_000
LARGE_REQUEST_MAX_POLL_SECONDS = 30.0
PENDING_REQUEST_POLL_JITTER = 0.2
# Each check of a pending scheduler allocation queries Slurm.
LAUNCH_CHECK_SECONDS = 30.0

_OPERATION_NOTICES = {
    "admit": "Registering requested work...",
    "admit_many": "Registering requested work...",
    "plan_run": "Planning requested work...",
    "supply_needed": "Checking worker capacity...",
    "supply": "Reconciling worker pool...",
    "status": "Inspecting artifacts...",
    "stop": "Requesting work cancellation...",
    "concurrency": "Updating CPU concurrency...",
    "gpu_concurrency": "Updating GPU concurrency...",
    "settings": "Reading scheduler settings...",
    "stop_workers": "Requesting worker shutdown...",
    "server_shutdown": "Stopping scheduler services...",
    "server_reload": "Reloading the scheduler...",
    "scheduler_info": "Inspecting the scheduler...",
    "purge_snapshot": "Preparing purge...",
    "gc": "Scanning derivative namespaces...",
    "hotfix": "Inspecting historical repair candidates...",
    "freshen": "Validating unchanged derivatives...",
    "cache": "Cleaning execution cache...",
    "repair_prepare": "Preparing registry repair...",
    "repair_finish": "Finalizing registry repair...",
    "promotion_preview": "Preparing derivative promotion...",
    "promotion_publish": "Publishing promoted derivatives...",
    "publish": "Publishing derivatives...",
    "branch_update": "Updating branch registration...",
    "environment_idle": "Checking environment activity...",
    "installation_activity": "Checking shared work...",
    "installation_prepare": "Preparing installation maintenance...",
    "installation_progress": "Waiting for shared work to stop...",
    "project_rename": "Renaming dataset...",
}


def _response_result(response: dict):
    """Return a scheduler result or raise its typed service error."""
    if "error" in response:
        raise SchedulerError(
            str(response["error"]),
            error_type=response.get("error_type"),
        )
    if "result" not in response:
        raise SchedulerError("Central scheduler returned a malformed response")
    return response["result"]


@dataclass(frozen=True)
class SchedulerEndpoint:
    """Pin the control store and implementation used to launch its service."""

    control: Path
    bids_root: Path
    source: object
    site: Path
    python: Path
    maintenance: bool = False


@dataclass(frozen=True)
class _DirectAttempt:
    """Retain one in-progress RPC without blocking terminal progress updates."""

    identity: tuple[str, int]
    results: queue.SimpleQueue

    def outcome(self) -> tuple[dict | None, BaseException | None] | None:
        """Return the completed response or error, if available."""
        try:
            return self.results.get_nowait()
        except queue.Empty:
            return None


def _start_direct_attempt(
    active: dict,
    record: dict,
    *,
    timeout: float,
    durable: bool,
    expires_at: float | None = None,
) -> _DirectAttempt:
    """Start one daemon RPC so the caller can continue rendering wait state."""
    from nro.orchestration.scheduler_rpc import request

    identity = (str(active["token"]), int(active["port"]))
    results = queue.SimpleQueue()

    def send_request() -> None:
        try:
            results.put(
                (
                    request(
                        active,
                        record,
                        timeout=timeout,
                        durable=durable,
                        expires_at=expires_at,
                    ),
                    None,
                )
            )
        except BaseException as error:
            results.put((None, error))

    threading.Thread(
        target=send_request,
        name="scheduler-client-rpc",
        daemon=True,
    ).start()
    return _DirectAttempt(identity, results)


def command(
    control: Path,
    bids_root: Path,
    *,
    allow_changed_checkout: bool = False,
    maintenance_checkout: Path | None = None,
) -> SchedulerEndpoint:
    """Capture the approved implementation used for scheduler coordination."""
    control = Path(control).expanduser().resolve()
    bids_root = Path(bids_root).expanduser().resolve()
    if not implementation_path(control).is_file():
        raise ValueError("Activate an approved main scheduler before submitting branch work")
    if maintenance_checkout is not None:
        from nro.orchestration.scheduler_implementation import (
            capture_maintenance_implementation,
        )

        source, site, python = capture_maintenance_implementation(
            control, bids_root, maintenance_checkout
        )
    else:
        source, site, python = capture_worker_implementation(
            control, bids_root, check_checkout=not allow_changed_checkout
        )
    return SchedulerEndpoint(
        control,
        bids_root,
        source,
        site,
        python,
        maintenance=maintenance_checkout is not None,
    )


class _ProgressNotice(SpinnerLine):
    """Render replaceable scheduler progress throughout a command lifecycle."""


def startup_notice(message: str) -> _ProgressNotice:
    """Begin replaceable progress before the scheduler exchange loop."""
    notice = _ProgressNotice()
    notice.update(message)
    return notice


def _progress_notice(record: dict | None, fallback: str) -> str:
    """Render one bounded progress record for the interactive wait line."""
    if record is None:
        return fallback
    phase = str(record["phase"])
    completed = int(record["completed"])
    total = int(record["total"])
    return f"{phase}: {completed:,}/{total:,}..." if total else f"{phase}..."


def _operation_notice(payload: dict) -> str:
    """Describe scheduler work without exposing internal RPC operation names."""
    operation = str(payload.get("operation") or "")
    if operation == "dataset_migration":
        return "Migrating project..." if payload.get("execute") else "Preparing migration..."
    if operation == "purge":
        count = len(payload.get("plan", ()))
        return f"Removing {count:,} work items..." if count else "Removing selected work..."
    return _OPERATION_NOTICES.get(operation, "Processing request...")


def _start_service(endpoint: SchedulerEndpoint, *, options: dict | None = None) -> str | None:
    """Submit one controller when this caller wins the atomic launch claim."""
    from nro.orchestration.scheduler_bus import (
        claim_launch,
        release_launch,
        submit_controller,
        update_launch_job,
        write_controller_script,
    )
    from nro.site.configuration import scheduler_partition, settings

    options = dict(options or {})
    unexpected = set(options) - {"partition", "account", "time", "memory", "cpus"}
    if unexpected:
        raise ValueError("Unsupported scheduler launch option(s): " + ", ".join(sorted(unexpected)))
    claim = claim_launch(endpoint.control)
    if claim is None:
        return None
    try:
        if not endpoint.maintenance and implementation_path(endpoint.control).is_file():
            # A caller, such as a worker started before an upgrade, may pin an
            # older source and site. A replacement scheduler always runs the
            # installed release. When the binding cannot be read, for example
            # while maintenance changes it, submit nothing: the scheduler would
            # refuse any other source at startup, and callers retry later.
            try:
                endpoint = _endpoint(
                    endpoint.control, endpoint.bids_root, allow_changed_checkout=True
                )
            except ValueError as error:
                print(
                    f"WARNING: not starting a scheduler; the installed release is unavailable: "
                    f"{error}",
                    file=sys.stderr,
                    flush=True,
                )
                release_launch(endpoint.control, claim.token)
                return None
        values = settings(path=endpoint.site)[0]
        run_locally = os.environ.get("NRO_SCHEDULER_LOCAL") == "1"
        if run_locally:
            from nro.orchestration.control_paths import ControlPaths

            local_command = endpoint.source.command(
                (
                    str(endpoint.python),
                    "-m",
                    "nro.orchestration.scheduler_service",
                    "--serve",
                    "--launch-token",
                    claim.token,
                    "--bids-root",
                    str(endpoint.bids_root),
                    "--idle-grace",
                    "1",
                ),
                site=endpoint.site,
            )
            environment = {
                **os.environ,
                "NRO_PROCESS_ROLE": "scheduler",
            }
            environment.pop("SLURM_JOB_ID", None)
            log = ControlPaths(endpoint.control).service / f"controller-local-{claim.token}.log"
            with log.open("ab") as stream:
                process = subprocess.Popen(
                    local_command,
                    stdin=subprocess.DEVNULL,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    env=environment,
                )
            job_id = f"local-{process.pid}"
        else:
            script = write_controller_script(
                endpoint.control,
                bids_root=endpoint.bids_root,
                token=claim.token,
                source=endpoint.source,
                site=endpoint.site,
                python=endpoint.python,
                partition=str(options.get("partition") or scheduler_partition(values)),
                account=options.get("account", values.get("account") or None),
                time_hours=int(options.get("time", values["scheduler_time"])),
                memory_gb=int(options.get("memory", values["scheduler_memory"])),
                cpus=int(options.get("cpus", values["scheduler_cpus"])),
            )
            job_id = submit_controller(script)
        update_launch_job(claim, job_id)
        return job_id
    except BaseException:
        release_launch(endpoint.control, claim.token)
        raise


def _run_once(endpoint: SchedulerEndpoint, record: dict, *, durable: bool = True) -> dict | None:
    """Run one retryable request through a fenced local coordinator."""
    from nro.orchestration.scheduler_bus import (
        claim_launch,
        read_progress,
        release_launch,
        update_launch_job,
    )

    claim = claim_launch(endpoint.control)
    if claim is None:
        return None
    command = endpoint.source.command(
        (
            str(endpoint.python),
            "-m",
            "nro.orchestration.scheduler_service",
            "--once",
            "--launch-token",
            claim.token,
            "--bids-root",
            str(endpoint.bids_root),
        ),
        site=endpoint.site,
    )
    environment = {**os.environ, "NRO_PROCESS_ROLE": "scheduler"}
    if endpoint.maintenance:
        environment["NRO_SCHEDULER_MAINTENANCE"] = "1"
    else:
        environment.pop("NRO_SCHEDULER_MAINTENANCE", None)
    environment.pop("SLURM_JOB_ID", None)
    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=environment,
        )
        update_launch_job(claim, f"local-{process.pid}")
        assert process.stdin is not None
        process.stdin.write(
            json.dumps(
                {"durable": durable, "record": record},
                separators=(",", ":"),
                sort_keys=True,
            )
        )
        process.stdin.close()
        process.stdin = None
        notice_text = _operation_notice(record["payload"])
        started = time.monotonic()
        notice = SpinnerLine()
        try:
            while True:
                try:
                    stdout, stderr = process.communicate(timeout=0.5)
                    break
                except subprocess.TimeoutExpired:
                    if time.monotonic() - started >= 0.75:
                        progress = read_progress(endpoint.control, str(record["id"]))
                        notice.update(_progress_notice(progress, notice_text))
        finally:
            notice.clear()
        if process.returncode:
            detail = stderr.strip() or stdout.strip() or f"status {process.returncode}"
            raise SchedulerError(f"One-shot scheduler update failed: {detail}")
        try:
            response = json.loads(stdout)
        except json.JSONDecodeError as error:
            raise SchedulerError("One-shot scheduler returned an invalid response") from error
        if not isinstance(response, dict):
            raise SchedulerError("One-shot scheduler returned an invalid response")
        return response
    except BaseException:
        release_launch(endpoint.control, claim.token)
        raise


def _service_available(
    endpoint: SchedulerEndpoint,
    *,
    require_service: bool,
    start_epoch: bool = False,
    scheduler_options: dict | None = None,
) -> bool:
    """Report whether a scheduler service will handle the request, starting one if required.

    With ``require_service``, a missing service is started and True is returned,
    unless an intentional shutdown is pending, which returns False. Without it,
    False means no service is running and the caller must run the request with a
    one-shot coordinator. ``start_epoch`` clears a pending shutdown first.

    ``scheduler_options`` configure the scheduler allocation when this call
    starts one. They have no effect on a scheduler that is already running.
    """
    from nro.orchestration.scheduler_bus import clear_shutdown, read_active, shutdown_pending

    if start_epoch:
        clear_shutdown(endpoint.control)
    elif require_service and shutdown_pending(endpoint.control):
        return False
    if read_active(endpoint.control) is None:
        if require_service:
            _start_service(endpoint, options=scheduler_options)
        else:
            return False
    return True


def start(
    control: Path,
    bids_root: Path,
    *,
    checkout: Path,
    options: dict | None = None,
) -> dict:
    """Start one scheduler allocation, or report the existing scheduler state."""
    from nro.orchestration.scheduler_bus import clear_shutdown, read_active, read_launch

    endpoint = _endpoint(control, bids_root)
    active = read_active(control)
    if active is not None:
        return {"state": "running", "job_id": str(active.get("job_id") or "")}
    launching = read_launch(control)
    if launching is not None:
        return {"state": "starting", "job_id": str(launching.get("job_id") or "")}
    clear_shutdown(control)
    job_id = _start_service(endpoint, options=options)
    if job_id is not None:
        return {"state": "submitted", "job_id": job_id}
    active = read_active(control)
    if active is not None:
        return {"state": "running", "job_id": str(active.get("job_id") or "")}
    launching = read_launch(control)
    return {"state": "starting", "job_id": str((launching or {}).get("job_id") or "")}


def _exchange(
    endpoint: SchedulerEndpoint,
    message: dict,
    *,
    notice: _ProgressNotice,
    descriptors: tuple[int, ...] = (),
    timeout: float | None = DEFAULT_RPC_TIMEOUT_SECONDS,
    require_service: bool = False,
    start_epoch: bool = False,
    durable: bool = True,
    scheduler_options: dict | None = None,
) -> dict:
    """Send one request directly, with a recovery record when required."""
    if descriptors:
        raise ValueError("The durable scheduler transport does not accept file descriptors")
    from nro.orchestration.scheduler_bus import (
        _launch_abandoned,
        create_message,
        read_active,
        read_launch,
        read_progress,
        read_startup_error,
        read_startup_progress,
    )

    kind = "worker" if message.get("operation") == "worker" else "command"
    record = create_message(message, kind=kind)
    message_id = str(record["id"])
    max_poll_seconds = (
        LARGE_REQUEST_MAX_POLL_SECONDS
        if len(json.dumps(record, separators=(",", ":"))) >= LARGE_REQUEST_BYTES
        else PENDING_REQUEST_MAX_POLL_SECONDS
    )
    try:
        service_available = _service_available(
            endpoint,
            require_service=require_service,
            start_epoch=start_epoch,
            scheduler_options=scheduler_options,
        )
    except Exception as error:
        raise SchedulerError(f"Could not start scheduler coordination: {error}") from error
    if not service_available and not require_service:
        # A one-shot coordinator executes the requested operation. Its errors
        # are operation failures, not scheduler-startup failures.
        response = _run_once(endpoint, record, durable=durable)
        if response is not None:
            return _response_result(response)
    started = time.monotonic()
    # A non-durable request is abandoned at its timeout, so the scheduler may
    # discard it instead of spending a registry transaction on it later.
    expires_at = None if durable or timeout is None else time.time() + timeout
    last_recovery_check = started
    last_launch_check = started
    ended_job: str | None = None
    active_token: str | None = None
    active_started: float | None = None
    attempted_endpoint: tuple[str, int] | None = None
    direct_attempt: _DirectAttempt | None = None
    pending_poll_seconds = PENDING_REQUEST_INITIAL_POLL_SECONDS
    acknowledged = False
    while True:
        launch = read_launch(endpoint.control)
        startup_progress = None
        if launch is not None:
            launch_token = str(launch.get("token") or "")
            startup_error = read_startup_error(endpoint.control, launch_token)
            if startup_error is not None:
                raise SchedulerError(
                    "Central scheduler could not start: " + str(startup_error["error"])
                )
            startup_progress = read_startup_progress(endpoint.control, launch_token)
        now = time.monotonic()
        active = read_active(endpoint.control)
        if active is not None:
            token = str(active["token"])
            if token != active_token:
                active_token = token
                active_started = now
                pending_poll_seconds = PENDING_REQUEST_INITIAL_POLL_SECONDS
            endpoint_identity = (
                str(active["token"]),
                int(active["port"]),
            )
            if endpoint_identity != attempted_endpoint:
                attempted_endpoint = endpoint_identity
                direct_attempt = _start_direct_attempt(
                    active,
                    record,
                    timeout=3600.0 if timeout is None else max(1.0, timeout),
                    durable=durable,
                    expires_at=expires_at,
                )
            outcome = direct_attempt.outcome() if direct_attempt is not None else None
            if outcome is not None:
                response, direct_error = outcome
                direct_attempt = None
                if direct_error is not None and not isinstance(
                    direct_error,
                    (ConnectionError, OSError, TimeoutError, ValueError),
                ):
                    raise direct_error
                if response is not None:
                    if response.get("error") == "Scheduler endpoint is obsolete":
                        response = None
                        continue
                    if response.get("pending") == message_id:
                        acknowledged = True
                        attempted_endpoint = None
                        time.sleep(
                            pending_poll_seconds
                            * random.uniform(
                                1.0 - PENDING_REQUEST_POLL_JITTER,
                                1.0 + PENDING_REQUEST_POLL_JITTER,
                            )
                        )
                        pending_poll_seconds = min(
                            max_poll_seconds,
                            pending_poll_seconds * 2.0,
                        )
                        continue
                    return _response_result(response)
        elif active_token is not None:
            launch_token = str(launch.get("token") or "") if launch is not None else ""
            if launch_token and launch_token != active_token:
                active_token = None
                active_started = None

        job_id = str(launch.get("job_id") or "") if launch is not None else ""
        waiting_for_slurm = (
            active_started is None and bool(job_id) and not job_id.startswith("local-")
        )
        if not waiting_for_slurm:
            ended_job = None
        elif now - last_launch_check >= LAUNCH_CHECK_SECONDS:
            last_launch_check = now
            if not _launch_abandoned(launch):
                ended_job = None
            elif ended_job != job_id:
                # Recovery below replaces an ended launch. Fail only when the
                # same ended job is still recorded at the next check.
                ended_job = job_id
            else:
                raise SchedulerError(
                    f"Scheduler allocation {job_id} ended before the scheduler started, "
                    "and no replacement allocation could be claimed"
                )
        if active_started is not None:
            timed_elapsed = now - active_started
        elif waiting_for_slurm:
            timed_elapsed = None
        else:
            timed_elapsed = now - started
        if timeout is not None and timed_elapsed is not None and timed_elapsed >= timeout:
            disposition = (
                f"request {message_id} remains recorded"
                if durable
                else f"non-durable request {message_id} did not complete"
            )
            raise SchedulerError(
                f"Central scheduler did not respond within {timeout:g} seconds; {disposition}"
            )
        if now - last_recovery_check >= 5.0:
            service_available = _service_available(
                endpoint,
                require_service=require_service,
                start_epoch=False,
                scheduler_options=scheduler_options,
            )
            if not service_available and not require_service:
                response = _run_once(endpoint, record, durable=durable)
                if response is not None:
                    return _response_result(response)
            last_recovery_check = now
            # An attempt that is still sending or waiting keeps its connection.
            # Resending a large record every few seconds made the scheduler
            # encode one copy per resend.
            if direct_attempt is None:
                attempted_endpoint = None
                direct_attempt = None
        elapsed = now - started
        if elapsed >= 0.75:
            progress = read_progress(endpoint.control, message_id) if durable else None
            fallback = (
                f"{startup_progress['phase']}..."
                if startup_progress is not None
                else "Waiting for the scheduler allocation..."
                if waiting_for_slurm
                else _operation_notice(message)
                if acknowledged
                else "Connecting to the scheduler..."
            )
            message_text = _progress_notice(progress, fallback)
            notice.update(message_text)
        time.sleep(0.1 if elapsed < 2 else 0.5)


def exchange(
    endpoint: SchedulerEndpoint,
    message: dict,
    *,
    descriptors: tuple[int, ...] = (),
    timeout: float | None = DEFAULT_RPC_TIMEOUT_SECONDS,
    require_service: bool = False,
    start_epoch: bool = False,
    durable: bool = True,
    progress: _ProgressNotice | None = None,
    scheduler_options: dict | None = None,
) -> dict:
    """Send one request while maintaining a single transient progress line."""
    notice = progress or _ProgressNotice()
    try:
        return _exchange(
            endpoint,
            message,
            notice=notice,
            descriptors=descriptors,
            timeout=timeout,
            require_service=require_service,
            start_epoch=start_epoch,
            durable=durable,
            scheduler_options=scheduler_options,
        )
    finally:
        notice.clear()


def _cached_status(control: Path, checkout: Path) -> dict:
    """Select one branch report from the last atomic read model."""
    from nro.orchestration.scheduler_bus import read_branch_snapshot

    return read_branch_snapshot(control, checkout)


def _endpoint(
    control: Path,
    bids_root: Path,
    *,
    allow_changed_checkout: bool = False,
    maintenance_checkout: Path | None = None,
) -> SchedulerEndpoint:
    with cache_lock(control):
        return command(
            control,
            bids_root,
            allow_changed_checkout=allow_changed_checkout,
            maintenance_checkout=maintenance_checkout,
        )


def supply(
    control: Path,
    bids_root: Path,
    *,
    checkout: Path,
    request_ids: list[str],
    options: dict,
    scheduler_options: dict | None = None,
) -> dict:
    """Start central workers after admission has published execution pins.

    ``scheduler_options`` configure the scheduler allocation if one must start.
    """
    endpoint = _endpoint(control, bids_root)
    if options.get("no_submit", False):
        return exchange(
            endpoint,
            dict(
                operation="supply",
                checkout=str(checkout),
                request_ids=request_ids,
                options=options,
            ),
        )
    preflight = exchange(
        endpoint,
        dict(
            operation="supply_needed",
            checkout=str(checkout),
            request_ids=request_ids,
            options=options,
        ),
    )
    if not preflight["needed"]:
        return {"submitted_workers": []}
    import getpass

    result = exchange(
        endpoint,
        dict(
            operation="supply",
            checkout=str(checkout),
            request_ids=request_ids,
            options=options,
            user=getpass.getuser(),
        ),
        timeout=None if options["local"] else DEFAULT_RPC_TIMEOUT_SECONDS,
        require_service=True,
        start_epoch=True,
        scheduler_options=scheduler_options,
    )
    if options["local"]:
        _wait_for_local_workers(Path(control), result["submitted_workers"])
    return result


def join_pool(control: Path, bids_root: Path) -> str | None:
    """Start the calling user's submission agent so their fairshare joins the pool.

    Returns the agent's Slurm job ID, or ``None`` when no agent applies. A
    failure to start the agent does not stop the run; the scheduler falls back
    to other agents or to its own user.
    """
    from nro.orchestration.submission_agent import ensure_agent
    from nro.site.configuration import settings

    endpoint = _endpoint(control, bids_root)
    try:
        return ensure_agent(
            endpoint.control,
            source=endpoint.source,
            site=endpoint.site,
            python=endpoint.python,
            values=settings(path=endpoint.site)[0],
        )
    except (OSError, RuntimeError, ValueError) as error:
        print(f"WARNING: could not start a submission agent: {error}", file=sys.stderr)
        return None


def stop_user(control: Path, bids_root: Path, *, checkout: Path, now: bool) -> dict:
    """Remove the calling user from the pool and stop their nro jobs.

    The scheduler stops routing to the user's agent, drains or stops the
    user's workers, and hands off or retires the scheduler if the user owns
    it. This process then cancels the user's own Slurm jobs, which only the
    user may do.
    """
    import getpass

    from nro.orchestration.scheduler_bus import read_active
    from nro.orchestration.submission_agent import stop_agent
    from nro.orchestration.submission_agents import job_owners, run_scancel

    user = getpass.getuser()
    result = {
        "user": user,
        "scheduler_active": False,
        "handoff_user": None,
        "retiring": False,
        "cancelled_jobs": [],
        "failures": [],
        "agent_job": None,
    }
    if read_active(control) is not None:
        reply = exchange(
            _endpoint(control, bids_root, allow_changed_checkout=True),
            {"operation": "stop_user", "checkout": str(checkout), "user": user, "now": now},
            timeout=CONTROL_RPC_TIMEOUT_SECONDS,
            durable=False,
        )
        result.update(
            scheduler_active=True,
            handoff_user=reply.get("handoff_user"),
            retiring=bool(reply.get("retiring")),
            scheduler_user=reply.get("scheduler_user"),
        )
        candidates = list(reply.get("job_ids", ())) + list(reply.get("queued_job_ids", ()))
        owners = job_owners(dict.fromkeys(candidates))
        own = [job_id for job_id in dict.fromkeys(candidates) if owners.get(job_id) == user]
        for job_id, error in run_scancel(own).items():
            if error is None:
                result["cancelled_jobs"].append(job_id)
            else:
                result["failures"].append(f"{job_id}: {error}")
    result["agent_job"] = stop_agent(control)
    return result


def _wait_for_local_workers(control: Path, worker_ids: list[str]) -> None:
    """Retain foreground semantics while the service remains free to coordinate."""
    from nro.orchestration.scheduler_bus import read_snapshot

    pending = set(worker_ids)
    seen: set[str] = set()
    started = time.monotonic()
    while pending:
        snapshot = read_snapshot(control) or {}
        states = {str(row["id"]): str(row["state"]) for row in snapshot.get("workers", ())}
        seen.update(pending.intersection(states))
        failed = {
            worker_id: states[worker_id]
            for worker_id in pending
            if states.get(worker_id) in {"lost", "terminated"}
        }
        if failed:
            details = ", ".join(f"{worker} ({state})" for worker, state in failed.items())
            raise SchedulerError(f"Local scheduler worker failed: {details}")
        pending = {
            worker_id
            for worker_id in pending
            if states.get(worker_id) not in {"exited", "terminated", "lost"}
        }
        if pending:
            if time.monotonic() - started >= 300:
                raise SchedulerError("Local scheduler worker did not finish within 300 seconds")
            time.sleep(0.1)
    if worker_ids and not seen:
        raise SchedulerError("Local scheduler worker exited before registration")


def status(
    control: Path,
    bids_root: Path,
    *,
    checkout: Path,
    mode: str,
    work_item_ids: list[int] | None = None,
) -> dict:
    """Read the cached snapshot or request an authoritative update barrier.

    work_item_ids limits verification to those work items and their downstream
    work items; None verifies every visible work item.
    """
    if mode == "cached":
        return _cached_status(control, checkout)
    if mode != "verify":
        raise ValueError("Unknown status mode")
    return exchange(
        _endpoint(control, bids_root),
        dict(
            operation="status",
            checkout=str(checkout),
            mode=mode,
            **({} if work_item_ids is None else {"work_item_ids": list(work_item_ids)}),
        ),
        timeout=UPDATED_STATUS_TIMEOUT_SECONDS,
        durable=False,
    )


def stop(control: Path, bids_root: Path, *, checkout: Path, project: str, selection: dict) -> dict:
    """Stop matching work through the branch-scoped service operation."""
    return exchange(
        # Cancellation must remain available while a shared checkout is ahead
        # of its active release.  The endpoint still uses the pinned active
        # implementation; only the otherwise-required checkout HEAD match is
        # relaxed so users can quiesce work before installation maintenance.
        _endpoint(control, bids_root, allow_changed_checkout=True),
        dict(operation="stop", checkout=str(checkout), project=project, selection=selection),
        timeout=CONTROL_RPC_TIMEOUT_SECONDS,
    )


def cancel_requests(
    control: Path,
    bids_root: Path,
    *,
    checkout: Path,
    requests: Sequence[tuple[str, str]],
) -> dict[str, int]:
    """Withdraw exact requests created by an interrupted run invocation."""
    grouped: dict[str, list[str]] = {}
    for project, request_id in requests:
        grouped.setdefault(project, []).append(request_id)
    totals = {"work_items": 0, "requests": 0, "attempts": 0}
    for project, request_ids in grouped.items():
        result = stop(
            control,
            bids_root,
            checkout=checkout,
            project=project,
            selection={
                "participants": (),
                "modules": (),
                "workflows": (),
                "lineages": (),
                "selectors": {},
                "include_dependents": False,
                "request_ids": request_ids,
            },
        )
        for key in totals:
            totals[key] += int(result[key])
    return totals


def logs(
    control: Path,
    bids_root: Path,
    *,
    checkout: Path,
    selection: dict,
    worker_level: bool,
    running_only: bool = False,
) -> dict:
    """Resolve logs from the cached read model without starting a service."""
    from nro.engine.cli import matches_module_lineage, matches_work_item_selectors
    from nro.orchestration.control_paths import ControlPaths

    report = _cached_status(control, checkout)
    requested_modules = set(selection["modules"])
    scientific_modules = requested_modules - {"bidsify"}
    scientific_selected = not requested_modules or bool(scientific_modules)
    visible = set(report["visible_ids"])
    selected = [
        row
        for row in report["rows"]
        if scientific_selected
        and row["id"] in visible
        and (not selection["projects"] or row["project"] in selection["projects"])
        and (not selection["participants"] or row["participant"] in selection["participants"])
        and (not scientific_modules or row["module"] in scientific_modules)
        and matches_module_lineage(
            row["module"], row.get("directory_label", ""), selection.get("lineages", ())
        )
        and (
            not selection["workflows"]
            or set(selection["workflows"]).intersection(
                str(row.get("workflow_ids") or "").split(",")
            )
        )
        and matches_work_item_selectors(json.loads(row["entities_json"]), selection["selectors"])
        and (not running_only or row.get("status") == "Running")
    ]
    if worker_level:
        paths = [row["worker_log_path"] for row in selected if row.get("worker_log_path")]
    else:
        paths = [row["log_path"] for row in selected if row.get("log_path")]
    if (
        "bidsify" in requested_modules
        and not selection["workflows"]
        and not selection.get("lineages")
        and set(selection["selectors"]) <= {"ses"}
    ):
        sessions = selection["selectors"].get("ses", ())
        control_paths = ControlPaths(control)
        paths.extend(
            str(control_paths.ingestion_for(row["branch"]) / f"{row['id']}.log")
            for row in report.get("ingestion", [])
            if (
                not selection.get("ingestion_projects")
                or row["project"] in selection["ingestion_projects"]
            )
            and (not selection["participants"] or row["participant"] in selection["participants"])
            and (not sessions or row["session"] in sessions)
            and row.get("branch")
            and (not running_only or row.get("state") == "running")
        )
    return {"paths": sorted(set(paths))}


def pool_operation(
    control: Path, bids_root: Path, *, checkout: Path, operation: str, concurrency=None
) -> dict:
    """Apply a global pool control through the service."""
    return exchange(
        _endpoint(
            control,
            bids_root,
            allow_changed_checkout=operation == "stop_workers",
        ),
        dict(operation=operation, checkout=str(checkout), concurrency=concurrency),
        timeout=CONTROL_RPC_TIMEOUT_SECONDS,
    )


def shutdown_service(
    control: Path,
    bids_root: Path,
    *,
    checkout: Path,
    allow_changed_checkout: bool = False,
) -> dict:
    """Record shutdown intent and stop the current controller after its response."""
    from nro.orchestration.scheduler_bus import read_active

    if read_active(control) is None:
        return {"stopping": False}
    return exchange(
        _endpoint(
            control,
            bids_root,
            allow_changed_checkout=allow_changed_checkout,
            maintenance_checkout=checkout if allow_changed_checkout else None,
        ),
        {"operation": "server_shutdown", "checkout": str(checkout)},
        timeout=CONTROL_RPC_TIMEOUT_SECONDS,
    )


def reload_service(control: Path, bids_root: Path, *, checkout: Path) -> dict:
    """Ask the active scheduler to re-execute as the installed release.

    The request is never recorded in the inbox: a replay in the reloaded
    process would otherwise reload it again.
    """
    return exchange(
        _endpoint(control, bids_root, allow_changed_checkout=True, maintenance_checkout=checkout),
        {"operation": "server_reload", "checkout": str(checkout)},
        timeout=CONTROL_RPC_TIMEOUT_SECONDS,
        durable=False,
    )


def service_info(control: Path, bids_root: Path, *, checkout: Path) -> dict:
    """Return the active scheduler's source digest, generation and process id."""
    return exchange(
        _endpoint(control, bids_root, allow_changed_checkout=True, maintenance_checkout=checkout),
        {"operation": "scheduler_info", "checkout": str(checkout)},
        timeout=CONTROL_RPC_TIMEOUT_SECONDS,
        durable=False,
    )


def maintenance(
    control: Path, bids_root: Path, *, checkout: Path, operation: str, **fields
) -> dict:
    """Run one scoped maintenance operation through the service."""
    if operation not in {
        "purge_snapshot",
        "purge",
        "gc",
        "hotfix",
        "freshen",
        "cache",
        "repair_prepare",
        "repair_finish",
        "promotion_preview",
        "promotion_publish",
        "publish",
        "branch_update",
        "environment_idle",
        "installation_activity",
        "installation_prepare",
        "installation_progress",
        "project_rename",
        "dataset_migration",
        "preparation_cancel",
    }:
        raise ValueError("Unsupported maintenance operation")
    timeout = (
        None
        if operation
        in {
            "purge",
            "gc",
            "promotion_publish",
            "publish",
            "project_rename",
            "hotfix",
            "freshen",
            "dataset_migration",
        }
        else MAINTENANCE_RPC_TIMEOUT_SECONDS
    )
    require_service = operation in {
        "dataset_migration",
        "project_rename",
        "hotfix",
        "preparation_cancel",
    }
    return exchange(
        _endpoint(
            control,
            bids_root,
            allow_changed_checkout=operation.startswith("installation_"),
            maintenance_checkout=checkout if operation.startswith("installation_") else None,
        ),
        dict(operation=operation, checkout=str(checkout), **fields),
        timeout=timeout,
        require_service=require_service,
        start_epoch=require_service,
    )
