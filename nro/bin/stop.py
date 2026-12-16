"""Stop selected nro work and its downstream dependents without removing demand."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from nro.engine.cli import add_core_selection_arguments, core_selection
from nro.orchestration.catalog import MODULES
from nro.orchestration.registry import Registry
from nro.orchestration.selection import selected_projects
from nro.orchestration.worker_control import cancel_worker_allocations


def build_parser(*, prog: str = "nro.bin.stop") -> argparse.ArgumentParser:
    """Construct the stop parser without executing the command."""
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    add_core_selection_arguments(parser, module_choices=MODULES)
    parser.add_argument(
        "-W",
        "--worker",
        "--workers",
        action="store_true",
        help="Stop all workers and their active work; cannot be combined with selectors",
    )
    parser.add_argument(
        "--scheduler",
        action="store_true",
        help="Stop all workers and their active work, then stop the scheduler",
    )
    parser.add_argument(
        "--user",
        action="store_true",
        help=(
            "Remove your fairshare from the shared pool: stop your submission agent and "
            "your workers, and hand the scheduler to another user if you own it. "
            "Your next `nro run` adds you back"
        ),
    )
    parser.add_argument(
        "--now",
        action="store_true",
        help="With --user, cancel your workers' active attempts instead of letting them finish",
    )
    parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help=(
            "Stop matching demand from every user and stop the shared attempt; "
            "does not delete completed derivatives or registry history"
        ),
    )
    parser.add_argument(
        "--only",
        action="store_true",
        help="Stop only the selected derivative rather than its downstream dependents",
    )
    return parser


def main(argv: list[str] | None = None, *, prog: str = "nro.bin.stop") -> None:
    """Stop selected work or shut down workers without deleting artifacts or demand.

    argv excludes the executable name; None reads the process arguments.
    prog controls help/error labels. Invalid arguments raise SystemExit.
    """
    args = build_parser(prog=prog).parse_args(argv)
    try:
        selection = core_selection(args)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    from nro.site import configuration as site

    bids_root = site.bids_root()
    modules = list(selection.modules)
    selectors = selection.work_item_entities
    total = {"work_items": 0, "requests": 0, "attempts": 0}
    from nro.orchestration.scheduler_implementation import implementation_path

    values = site.settings()[0]
    branch_execution = (
        site.installation_record().get("mode") in {"personal", "shared", "branch"}
        or implementation_path(Path(values["registry"])).is_file()
    )
    if args.now and not args.user:
        raise SystemExit("--now requires --user")
    pool_control = args.worker or args.scheduler or args.user
    if args.user and (args.worker or args.scheduler):
        raise SystemExit("--user cannot be combined with --worker or --scheduler")
    if pool_control and (
        selection.projects
        or selection.participants
        or selection.modules
        or selection.workflows
        or selection.lineages
        or selection.runs
        or selection.spaces
        or selection.smoothing
        or selection.analyses
        or selection.models
        or selection.model_sets
        or args.only
        or args.force
    ):
        raise SystemExit(
            "--worker, --scheduler, and --user control the global pool and cannot use selectors"
        )
    if args.user:
        if not branch_execution:
            raise SystemExit("--user requires a scheduler-managed installation")
        _stop_user(Path(values["registry"]), bids_root, checkout=site.CHECKOUT, now=args.now)
        return
    if branch_execution and not pool_control:
        from nro.orchestration.scheduler_client import stop

        for project in selected_projects(bids_root, selection.projects):
            result = stop(
                Path(values["registry"]),
                bids_root,
                checkout=site.CHECKOUT,
                project=project,
                selection=dict(
                    participants=selection.participants,
                    modules=modules,
                    workflows=selection.workflows,
                    lineages=selection.lineages,
                    selectors=selectors,
                    include_dependents=not args.only,
                    force=args.force,
                ),
            )
            for key, value in result.items():
                total[key] += value
        print(
            f"Stopped {total['work_items']} work-item demand(s) across {total['requests']} request(s); "
            f"signalled {total['attempts']} running attempt(s)."
        )
        return
    if pool_control:
        if branch_execution:
            from nro.orchestration.scheduler_client import pool_operation, shutdown_service

            shutdown = pool_operation(
                Path(values["registry"]),
                bids_root,
                checkout=site.CHECKOUT,
                operation="stop_workers",
            )
            stopped_jobs, failures = shutdown["stopped_jobs"], shutdown["failures"]
        else:
            registry = Registry.for_project("", bids_root=bids_root)
            if not registry.existing_database_path().is_file():
                raise SystemExit("No central nro registry found")
            shutdown = registry.request_worker_shutdown()
            stopped_jobs, failures = cancel_worker_allocations(registry, shutdown)
        print(
            f"Requested shutdown of {shutdown['workers']} worker(s); interrupted "
            f"{shutdown['attempts']} active work-item attempt(s); cancelled "
            f"{shutdown['submission_count']} pending/active "
            f"worker submission(s), including {stopped_jobs} Slurm job(s)."
        )
        for failure in failures:
            print(f"WARNING: could not cancel Slurm job {failure}")
        if args.scheduler:
            if branch_execution:
                scheduler = shutdown_service(
                    Path(values["registry"]), bids_root, checkout=site.CHECKOUT
                )
                if scheduler["stopping"]:
                    print("Requested scheduler shutdown.")
                else:
                    print("No live scheduler was running.")
            else:
                print("No scheduler service is active in this installation mode.")
        return
    projects = selected_projects(bids_root, selection.projects)
    if not projects:
        raise SystemExit("No nro projects found in the central registry")
    central_registry = Registry.for_project(projects[0], bids_root=bids_root)
    for project in projects:
        registry = Registry.for_project(project, bids_root=bids_root)
        result = registry.request_stop(
            participants=selection.participants,
            modules=modules,
            workflows=selection.workflows,
            lineages=selection.lineages,
            selectors=selectors,
            include_dependents=not args.only,
            force=args.force,
        )
        for key, value in result.items():
            total[key] += value
    for submission_id, job_id in central_registry.unused_queued_worker_jobs():
        result = subprocess.run(["scancel", job_id], text=True, capture_output=True)
        central_registry.update_submission(
            submission_id, state="cancelled" if result.returncode == 0 else "error"
        )
    print(
        f"Stopped {total['work_items']} work-item demand(s) "
        f"across {total['requests']} request(s); "
        f"signalled {total['attempts']} running attempt(s)."
    )


def _stop_user(control: Path, bids_root: Path, *, checkout: Path, now: bool) -> None:
    from nro.orchestration.scheduler_client import stop_user

    result = stop_user(control, bids_root, checkout=checkout, now=now)
    user = result["user"]
    if result["agent_job"]:
        print(f"Stopped the submission agent for {user} (Slurm job {result['agent_job']}).")
    if not result["scheduler_active"]:
        print("No scheduler is running.")
    else:
        verb = "Cancelled" if now else "Cancelled queued"
        print(
            f"{verb} {len(result['cancelled_jobs'])} of your worker job(s). "
            + (
                "Their active attempts return to the queue."
                if now
                else "Your running workers finish their current attempts and then exit."
            )
        )
        if result["handoff_user"]:
            print(f"The scheduler is moving to {result['handoff_user']}.")
        elif result["retiring"]:
            print(
                "No other user is in the pool, so the scheduler stops once the remaining "
                "workers exit. Demand is kept; the next `nro run` resumes it."
            )
    for failure in result["failures"]:
        print(f"WARNING: could not cancel Slurm job {failure}")
    print("Your next `nro run` adds you back to the pool.")


if __name__ == "__main__":
    main()
