"""Prepare and publish the main installation without discarding queued demand."""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path
from typing import Callable, Literal

from nro.orchestration.branch_store import BranchStore
from nro.orchestration.registry import Registry
from nro.orchestration.releases import ReleaseStore, tagged_source
from nro.orchestration.scheduler_implementation import activate

MaintenanceAction = Literal["drain", "stop"]


def _remove_legacy_planner_state(control: Path) -> None:
    """Remove retired planner election state after orchestration is quiescent."""
    root = Path(control) / "shared/planner"
    (root / "active.json").unlink(missing_ok=True)
    shutil.rmtree(root / "launch", ignore_errors=True)
    for script in root.glob("planner-*.sbatch"):
        script.unlink(missing_ok=True)


def _repair_scientific_schemas(registry: Registry) -> list[dict]:
    """Rebuild incompatible branch storage and report each replacement."""
    from nro.orchestration.scheduler_repair import repair_scientific_schemas

    repaired = repair_scientific_schemas(registry)
    for item in repaired:
        if item["backup"] is not None:
            if item.get("action") == "migrated":
                print(
                    f"Migrated scientific schema {item['stored_schema']} to {item['schema']} "
                    f"for branch {item['branch']}; backup: {item['backup']}",
                    flush=True,
                )
            else:
                print(
                    f"Rebuilt scientific schema {item['stored_schema']} as {item['schema']} "
                    f"for branch {item['branch']} with {item['work_items']} recovered work "
                    f"item(s); backup: {item['backup']}",
                    flush=True,
                )
        for message in item["unavailable"]:
            print(f"Could not recover branch {item['branch']}: {message}", flush=True)
    return repaired


def _set_installation_barrier(registry: Registry, checkout: Path, *, action: str) -> None:
    """Record an installation barrier after direct, quiescent registry maintenance."""
    with registry.connection(write=True) as db:
        db.executemany(
            "INSERT INTO metadata(key,value) VALUES (?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (
                ("maintenance_mode", "installation"),
                ("installation_checkout", str(checkout)),
                ("installation_action", action),
            ),
        )


def _wait_for_scheduler_shutdown(control: Path, *, timeout: float = 60.0) -> None:
    """Wait until the scheduler releases its active-service record."""
    from nro.orchestration.scheduler_bus import read_active

    deadline = time.monotonic() + timeout
    while read_active(control) is not None:
        if time.monotonic() >= deadline:
            raise RuntimeError("Scheduler did not release installation maintenance")
        time.sleep(0.1)


def _cancel_orphaned_scheduler_requests(registry: Registry) -> int:
    """Cancel durable requests only after their scheduler is definitively absent."""
    from nro.orchestration.scheduler_requests import cancel_orphaned_for_maintenance

    return cancel_orphaned_for_maintenance(registry)


def _quiesce_service(
    registry: Registry,
    *,
    checkout: Path,
    confirm: Callable[[dict], MaintenanceAction | None],
    poll_interval: float,
    report_interval: float,
) -> tuple[dict, dict]:
    """Ask the live scheduler to quiesce its pool and release the registry."""
    from nro.orchestration.scheduler_client import maintenance, shutdown_service

    control, bids_root = registry.paths.control, registry.paths.bids_root
    summary = maintenance(
        control,
        bids_root,
        checkout=checkout,
        operation="installation_activity",
    )
    action = None
    if any(summary.values()):
        action = confirm(summary)
        if action is None:
            raise RuntimeError("Shared installation cancelled; the worker pool was not changed")
    progress = maintenance(
        control,
        bids_root,
        checkout=checkout,
        operation="installation_prepare",
        action=action or "drain",
    )
    next_report = 0.0
    while not progress["done"]:
        if progress["failures"]:
            raise RuntimeError(
                "Could not stop worker allocation(s): " + "; ".join(progress["failures"])
            )
        now = time.monotonic()
        if now >= next_report:
            print(
                f"Waiting for {progress['attempts']} derivative attempt(s), "
                f"{progress['ingestion']} ingestion stage(s), and "
                f"{progress['workers'] + progress['submissions']} worker allocation(s)...",
                flush=True,
            )
            next_report = now + report_interval
        time.sleep(poll_interval)
        progress = maintenance(
            control,
            bids_root,
            checkout=checkout,
            operation="installation_progress",
        )
    shutdown_service(
        control,
        bids_root,
        checkout=checkout,
        allow_changed_checkout=True,
    )
    _wait_for_scheduler_shutdown(control)
    # The caller cancels orphaned requests: the registry may still have the
    # previous release's schema, which this release opens only after migrating.
    return summary, progress


def prepare_pool(
    registry: Registry,
    *,
    checkout: Path,
    confirm: Callable[[dict], MaintenanceAction | None],
    poll_interval: float = 5.0,
    report_interval: float = 30.0,
    update_schema: bool = False,
) -> dict:
    """Quiesce workers under an installation barrier while preserving demand."""
    checkout = Path(checkout).expanduser().resolve()
    from nro.orchestration.selection import discover_bids_inventory
    from nro.site.maintenance import MaintenanceJournal, audit_shared_state

    journal = MaintenanceJournal(registry.paths.control, checkout)
    from nro.orchestration.scheduler_implementation import implementation_path

    if not implementation_path(registry.paths.control).is_file():
        # Initial activation has no controller implementation to launch. This
        # is the one normal offline bootstrap of the scheduler database.
        registry.initialize()
        _cancel_orphaned_scheduler_requests(registry)
        activity = registry.worker_pool_activity()
        from nro.orchestration.worker_control import active_pool_members

        workers, jobs = active_pool_members(activity)
        if not workers and not jobs and (activity["workers"] or activity["submissions"]):
            shutdown = registry.request_worker_shutdown(all_users=True)
            registry.confirm_worker_shutdown(row["id"] for row in shutdown["worker_rows"])
            for submission in activity["submissions"]:
                registry.update_submission(submission["id"], state="cancelled")
            activity = registry.worker_pool_activity()
        if activity["workers"] or activity["submissions"]:
            raise RuntimeError(
                "An unmanaged worker pool is still active; stop it before scheduler activation"
            )
        _set_installation_barrier(registry, checkout, action="drain")
        _remove_legacy_planner_state(registry.paths.control)
        audit = audit_shared_state(registry, discover_bids_inventory(registry.paths.bids_root))
        journal.record("audited", audit=audit.as_dict())
        if audit.fatal_errors:
            raise RuntimeError(
                "Shared-maintenance audit failed:\n- " + "\n- ".join(audit.fatal_errors)
            )
        for message in audit.ownership_errors:
            print(f"Corrupt or obsolete derivative ownership: {message}", flush=True)
        scientific = _repair_scientific_schemas(registry)
        result = {
            "workers": 0,
            "submissions": 0,
            "attempts": 0,
            "ingestion": 0,
            "action": "drain",
            "done": True,
            "stopped_jobs": [],
            "failures": [],
            "scientific": scientific,
        }
        journal.finish(result=result)
        return result
    control = registry.paths.control
    from nro.orchestration.registry import SCHEMA_VERSION
    from nro.orchestration.scheduler_bus import read_active

    summary = None
    progress = None
    if read_active(control) is not None:
        journal.record("quiescing")
        summary, progress = _quiesce_service(
            registry,
            checkout=checkout,
            confirm=confirm,
            poll_interval=poll_interval,
            report_interval=report_interval,
        )

    stored_schema = registry.stored_schema_version()
    if stored_schema == SCHEMA_VERSION:
        # A stopped, crashed or cancelled controller cannot finish its durable
        # transport records. Reconcile them before a one-shot maintenance
        # coordinator can mistake those records for work that should be
        # resumed. A registry with an older schema is reconciled after its
        # migration below, since this release cannot open it before then.
        _cancel_orphaned_scheduler_requests(registry)
    if stored_schema != SCHEMA_VERSION:
        if not update_schema:
            raise RuntimeError(
                f"Scheduler schema {stored_schema} does not match {SCHEMA_VERSION}; "
                "shared installation maintenance must update it"
            )
        activity = registry.worker_pool_activity(for_repair=True)
        stopped = None
        if activity["workers"] or activity["submissions"]:
            choice = confirm(
                {
                    "workers": len(activity["workers"]),
                    "submissions": len(activity["submissions"]),
                    "attempts": 0,
                    "ingestion": 0,
                }
            )
            if choice != "stop":
                raise RuntimeError(
                    "An incompatible scheduler schema cannot be drained by the new release; "
                    "wait for current work to finish or rerun maintenance and choose stop"
                )
            from nro.orchestration.worker_control import stop_worker_pool_for_repair

            stopped = stop_worker_pool_for_repair(registry)
        from nro.orchestration.registry_schema import SCHEMA as SCHEDULER_SCHEMA

        if SCHEDULER_SCHEMA.supports(stored_schema):
            backup = registry.migrate_schema()
            if stopped is not None:
                # The repair stop leaves worker bookkeeping alone because this
                # release cannot write the older schema. Record the confirmed
                # stop now, or its attempts would still block activation.
                registry.confirm_worker_shutdown(row["id"] for row in stopped["worker_rows"])
                for submission in activity["submissions"]:
                    registry.update_submission(submission["id"], state="cancelled")
            _cancel_orphaned_scheduler_requests(registry)
            if summary is None:
                if stopped is not None:
                    # Only a repair stop in this run sets the repair barrier. With
                    # no pool to stop, an earlier interrupted maintenance run may
                    # have left its installation barrier, which is replaced below.
                    registry.finish_repair_stop()
            print(
                f"Migrated scheduler schema {stored_schema} to {SCHEMA_VERSION}; backup: {backup}",
                flush=True,
            )
        else:
            from nro.orchestration.scheduler_repair import repair_for_installation

            repaired = repair_for_installation(registry, checkout=checkout)
            _set_installation_barrier(registry, checkout, action="stop")
            print(
                f"Rebuilt scheduler schema {stored_schema} as {SCHEMA_VERSION}; "
                f"backup: {repaired['backup']}",
                flush=True,
            )
        if summary is None:
            _set_installation_barrier(registry, checkout, action="stop")
            summary = {
                "workers": len(activity["workers"]),
                "submissions": len(activity["submissions"]),
                "attempts": 0,
                "ingestion": 0,
            }
            progress = {
                **summary,
                "action": "stop",
                "done": True,
                "stopped_jobs": [],
                "failures": [],
            }

    audit = audit_shared_state(registry, discover_bids_inventory(registry.paths.bids_root))
    journal.record("audited", audit=audit.as_dict())
    if audit.fatal_errors:
        raise RuntimeError("Shared-maintenance audit failed:\n- " + "\n- ".join(audit.fatal_errors))
    for message in audit.ownership_errors:
        print(f"Corrupt or obsolete derivative ownership: {message}", flush=True)

    if summary is None:
        journal.record("quiescing", audit=audit.as_dict())
        summary, progress = _quiesce_service(
            registry,
            checkout=checkout,
            confirm=confirm,
            poll_interval=poll_interval,
            report_interval=report_interval,
        )
    assert progress is not None
    _remove_legacy_planner_state(registry.paths.control)
    journal.record("rebuilding", audit=audit.as_dict())
    scientific = _repair_scientific_schemas(registry)
    result = {**summary, **progress, "scientific": scientific}
    journal.finish(result=result)
    return result


def _warm_fingerprints(registry: Registry, checkout: Path) -> None:
    """Cache scientific-contract fingerprints for the release being activated.

    The scheduler tags fingerprints with the digest of the source it runs, which
    is this checkout's. Computing them here, while maintenance keeps the
    scheduler stopped, spares the first request after a release from
    recomputing every project's contracts. The cache only saves time, so a
    failure is reported and activation continues.
    """
    from nro.orchestration.artifact_resolution import fingerprint_canonicalization
    from nro.orchestration.branch_reconciliation import warm_fingerprints
    from nro.orchestration.source_snapshots import source_fingerprint

    try:
        if fingerprint_canonicalization() != source_fingerprint(checkout):
            print(
                "Skipped caching scientific-contract fingerprints: maintenance is not "
                "running the release source",
                flush=True,
            )
            return
        count = warm_fingerprints(
            registry,
            progress=lambda done: print(
                f"Cached {done:,} scientific-contract fingerprints", flush=True
            ),
        )
    except Exception as error:  # noqa: BLE001 - the cache is an optimization.
        print(
            f"Could not cache scientific-contract fingerprints ({type(error).__name__}: "
            f"{error}); the first request will compute them",
            file=sys.stderr,
            flush=True,
        )
        return
    if count:
        print(f"Cached scientific-contract fingerprints for {count:,} work items", flush=True)


def _warm_fingerprints_in_environment(
    registry: Registry, checkout: Path, installation: dict
) -> None:
    """Run `_warm_fingerprints` with the installation's dependency environment.

    Canonicalizing some modules' contracts imports scientific packages, such
    as numpy for contrasts, that the bootstrap interpreter running maintenance
    does not have. The cache only saves time, so a failure is reported and
    activation continues.
    """
    import dataclasses
    import os
    import subprocess

    python = Path(str(installation.get("environment") or "")) / "bin" / "python"
    if not (python.is_file() and os.access(python, os.X_OK)):
        _warm_fingerprints(registry, checkout)
        return
    paths = {key: str(value) for key, value in dataclasses.asdict(registry.paths).items()}
    env = {**os.environ, "PYTHONPATH": str(checkout)}
    try:
        result = subprocess.run(
            [
                str(python),
                "-B",
                "-m",
                "nro.site.fingerprint_warmup",
                str(checkout),
                json.dumps(paths),
            ],
            cwd=checkout,
            env=env,
            check=False,
        )
    except OSError as error:
        print(
            f"Could not cache scientific-contract fingerprints ({error}); "
            "the first request will compute them",
            file=sys.stderr,
            flush=True,
        )
        return
    if result.returncode:
        print(
            f"Could not cache scientific-contract fingerprints (exit status "
            f"{result.returncode}); the first request will compute them",
            file=sys.stderr,
            flush=True,
        )


def publish(
    checkout: Path,
    registry: Registry,
    *,
    installation: dict | None = None,
    after_activate: Callable[[dict], None] | None = None,
) -> dict:
    """Publish a validated environment and scheduler binding under the maintenance barrier.

    ``after_activate`` marks a live upgrade: the running scheduler keeps the
    registry, so publication neither opens it nor needs the maintenance
    barrier, and the callback reloads the scheduler once the binding is
    written. If the callback raises, the previous record and binding are
    restored.
    """
    checkout = Path(checkout).expanduser().resolve()
    tagged_source(checkout)
    branches = BranchStore(registry.paths.control)
    snapshot = branches.initialize()
    main = snapshot.topology.records["main"]
    if checkout not in main.checkouts:
        snapshot = branches.authorize_checkout("main", checkout, revision=snapshot.revision)
    release = ReleaseStore(branches).record_tagged(checkout)
    from nro.engine.io import atomic_write_text
    from nro.orchestration.scheduler_implementation import implementation_path
    from nro.site.bootstrap import RECORD
    from nro.site.configuration import installation_record

    installation = dict(installation or installation_record(checkout))
    if installation.get("mode") not in {"shared", "personal"} or installation.get(
        "checkout"
    ) != str(checkout):
        raise ValueError(
            "Publication requires a matching personal or shared installation candidate"
        )
    if not installation.get("ready"):
        raise ValueError("Publication requires a validated installation candidate")
    installation["release"] = release
    record_path = checkout / RECORD
    binding_path = implementation_path(registry.paths.control)
    previous_record = record_path.read_bytes() if record_path.is_file() else None
    previous_binding = binding_path.read_bytes() if binding_path.is_file() else None
    live = after_activate is not None
    if not live:
        # The live scheduler owns the registry; it fills the cache after reloading.
        _warm_fingerprints_in_environment(registry, checkout, installation)
    try:
        implementation = activate(
            registry,
            checkout,
            installation_maintenance=not live,
            live=live,
            installation=installation,
            installation_path=record_path,
        )
        if after_activate is not None:
            after_activate(implementation)
    except BaseException:
        if previous_record is None:
            record_path.unlink(missing_ok=True)
        else:
            atomic_write_text(record_path, previous_record.decode("utf-8"), durable=True)
        if previous_binding is None:
            binding_path.unlink(missing_ok=True)
        else:
            atomic_write_text(binding_path, previous_binding.decode("utf-8"), durable=True)
        raise
    return {"release": release, "implementation": implementation}


def live_upgrade_blocker(registry: Registry, *, checkout: Path) -> str | None:
    """Return why the live scheduler cannot reload into this release, if anything.

    The running scheduler owns the registry, so its schema versions come from
    ``scheduler_info`` instead of the database.
    """
    from nro.orchestration.branch_registry import SCHEMA_VERSION as BRANCH_SCHEMA_VERSION
    from nro.orchestration.registry_schema import SCHEMA, SCHEMA_VERSION
    from nro.orchestration.scheduler_bus import read_active
    from nro.orchestration.scheduler_client import SchedulerError, service_info
    from nro.orchestration.worker_protocol import WORKER_PROTOCOL

    control = registry.paths.control
    if read_active(control) is None:
        return "no scheduler is active"
    try:
        info = service_info(control, registry.paths.bids_root, checkout=checkout)
    except (SchedulerError, OSError, ValueError) as error:
        return f"the running scheduler cannot report its release ({error})"
    if not isinstance(info, dict) or "schema_version" not in info:
        return "the running scheduler predates live upgrades"
    running = int(info["schema_version"])
    if running > SCHEMA_VERSION or (running != SCHEMA_VERSION and not SCHEMA.supports(running)):
        return f"the registry schema cannot change from {running} to {SCHEMA_VERSION} live"
    if int(info["branch_schema_version"]) != BRANCH_SCHEMA_VERSION:
        return "the scientific registry schema changes"
    if int(info["worker_protocol"]) < WORKER_PROTOCOL - 1:
        return "the worker protocol changes by more than one version"
    return None


def reload_live_scheduler(
    registry: Registry,
    *,
    checkout: Path,
    source_digest: str,
    poll_interval: float = 1.0,
) -> dict:
    """Reload the active scheduler into ``source_digest`` and wait for it to serve.

    The wait has no deadline: it lasts while the scheduler keeps its lease
    fresh, however long its current work or a migration takes. A request that
    times out while the lease is live counts as busy, not failed. Raises RuntimeError when the
    scheduler restores the previous release or stops; the caller then
    restores the previous binding.
    Once the reloaded scheduler has migrated the registry, the new binding
    must stay, so a failure is reported as a warning instead.
    """
    from nro.orchestration.control_paths import ControlPaths
    from nro.orchestration.scheduler_bus import read_active
    from nro.orchestration.scheduler_client import reload_service

    control = registry.paths.control
    bids_root = registry.paths.bids_root
    before = read_active(control)
    if before is None:
        raise RuntimeError("No scheduler is active to reload")
    reload_service(control, bids_root, checkout=checkout)
    print("Reloading the shared scheduler into the new release...", flush=True)
    service = ControlPaths(control).service
    migrated = service / f"reload-migrated-{before['token']}.json"
    try:
        return _await_reload(
            control,
            bids_root,
            checkout=checkout,
            source_digest=source_digest,
            failure=service / f"reload-failed-{before['token']}.json",
            poll_interval=poll_interval,
        )
    except RuntimeError as error:
        if not migrated.is_file():
            raise
        # Only the new release can read the migrated registry, so the binding
        # stays; a replacement scheduler starts from it.
        print(
            f"WARNING: {error}. The registry was already migrated, so the new release "
            "stays installed and a replacement scheduler will start from it.",
            flush=True,
        )
        return {"source_digest": source_digest, "replacement": True}
    finally:
        migrated.unlink(missing_ok=True)


def _await_reload(
    control: Path,
    bids_root: Path,
    *,
    checkout: Path,
    source_digest: str,
    failure: Path,
    poll_interval: float,
) -> dict:
    """Poll until the scheduler serves ``source_digest`` or reports a failure."""
    from nro.orchestration.errors import SchedulerError
    from nro.orchestration.scheduler_bus import read_active, reloading
    from nro.orchestration.scheduler_client import service_info

    reported = None
    busy_reported = False
    while True:
        time.sleep(poll_interval)
        if failure.is_file():
            detail = json.loads(failure.read_text()).get("error", "unknown error")
            failure.unlink(missing_ok=True)
            raise RuntimeError(f"The scheduler could not start the new release: {detail}")
        active = read_active(control)
        if active is None:
            raise RuntimeError("The scheduler stopped during its reload")
        phase = reloading(control)
        if phase:
            if phase["phase"] != reported:
                reported = phase["phase"]
                print(f"  {reported}...", flush=True)
            continue
        try:
            info = service_info(control, bids_root, checkout=checkout)
        except SchedulerError:
            # The previous release finishes its current pass before it marks the
            # lease as reloading, and a long pass outlasts one request. The live
            # lease shows it is still working, so keep waiting.
            if not busy_reported:
                busy_reported = True
                print("  Waiting for the scheduler to finish its current work...", flush=True)
            continue
        if info.get("source_digest") == source_digest:
            print("The shared scheduler now runs the new release.", flush=True)
            return info
        if reported is not None:
            raise RuntimeError("The scheduler came back on another release")
        # The old process may answer before it marks its lease as reloading.
