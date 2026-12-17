"""Request workflow endpoints and supply a shared Slurm worker pool."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

from nro.definitions.store import ConfigStore
from nro.engine.cli import (
    CoreSelection,
    add_core_selection_arguments,
    confirm,
    core_selection,
    matches_module_lineage,
    matches_work_item_selectors,
)
from nro.orchestration.catalog import MODULES, normalize_module, terminal_modules
from nro.orchestration.contracts import is_project_scope, subject_label
from nro.orchestration.discovery import register_existing_artifacts
from nro.orchestration.manifests import assess_registry
from nro.orchestration.planner import Planner, PlanningResult, RegisteredTarget
from nro.orchestration.registry import Registry
from nro.orchestration.resources import (
    GPU_RESOURCE_CLASS,
    LONG_CPU_RESOURCE_CLASS,
    SCHEDULABLE_RESOURCE_CLASSES,
    memory_tiers,
)
from nro.orchestration.selection import discover_bids_inventory
from nro.orchestration.submission import _submit_workers, _write_worker_script
from nro.orchestration.worker_control import stop_worker_pool_for_repair
from nro.site.slurm_arguments import (
    WORKER_GROUPS,
    add_slurm_arguments,
    apply_slurm_arguments,
    scheduler_options,
)

_RESUMABLE_STATUSES = frozenset({"Queued", "Waiting", "Stopped", "Held", "Timeout", "Error"})
_DEMAND_GATED_RESUME_STATUSES = frozenset({"Missing", "Stale", "Corrupt", "Blocked"})


def _confirm_repair_with_workers(activity: dict) -> bool:
    workers = len(activity["workers"])
    submissions = len(activity["submissions"])
    print(
        f"Registry repair must stop the shared worker pool ({workers} active "
        f"worker(s), {submissions} active/pending submission(s)).",
        file=sys.stderr,
    )
    return confirm("Stop all workers and continue with repair?")


def _unavailable_records(plan: PlanningResult) -> list[dict[str, str]]:
    return [
        {
            "project": item.project,
            "participant": item.participant,
            "module": item.module,
            "reason": item.reason,
        }
        for item in dict.fromkeys(plan.unavailable)
    ]


def _report_unavailable(plan: PlanningResult) -> None:
    records = _unavailable_records(plan)
    if not records:
        return
    print(
        f"Skipped {len(records)} unavailable participant/module selection(s):",
        file=sys.stderr,
    )
    for item in records:
        print(
            f"  {item['project']}/{subject_label(item['participant'])} {item['module']}: {item['reason']}",
            file=sys.stderr,
        )


def _cancel_interrupted_requests(
    cancel,
    control: Path,
    bids_root: Path,
    checkout: Path,
    requests: tuple[tuple[str, str], ...],
) -> None:
    """Withdraw requests committed before an interrupted run could return."""
    try:
        result = cancel(
            control,
            bids_root,
            checkout=checkout,
            requests=requests,
        )
    except Exception as error:
        identifiers = ", ".join(request_id for _project, request_id in requests)
        print(
            "Run was interrupted after request admission, and automatic withdrawal failed: "
            f"{error}. Use `nro stop` with the original selectors. Admitted request IDs: "
            f"{identifiers}",
            file=sys.stderr,
        )
        raise SystemExit(130) from None
    print(
        "Run interrupted; withdrew "
        f"{result['requests']} request(s) and {result['work_items']} demand link(s).",
        file=sys.stderr,
    )
    raise SystemExit(130)


def _resumable_rows(
    rows: list[dict], selection: CoreSelection, *, visible_ids: set[int] | None = None
) -> list[dict]:
    """Select registered work that can be resumed without broadening demand."""
    modules = {normalize_module(value) for value in selection.modules}
    workflows = set(selection.workflows)
    selected = []
    for row in rows:
        if visible_ids is not None and int(row["id"]) not in visible_ids:
            continue
        status = str(row["status"])
        if status not in _RESUMABLE_STATUSES and not (
            row.get("demanded") and status in _DEMAND_GATED_RESUME_STATUSES
        ):
            continue
        if "resume_workflow_ids" in row and not row.get("resume_workflow_ids"):
            # Dependencies are reconstructed from the requested terminal.  Do
            # not independently re-plan every member of its closure.
            continue
        if selection.projects and row["project"] not in selection.projects:
            continue
        if selection.participants and row["participant"] not in selection.participants:
            continue
        if modules and row["module"] not in modules:
            continue
        row_workflows = set(filter(None, str(row.get("workflow_ids") or "").split(",")))
        if workflows and not workflows.intersection(row_workflows):
            continue
        if not matches_module_lineage(
            row["module"], row.get("directory_label", ""), selection.lineages
        ):
            continue
        if not matches_work_item_selectors(
            json.loads(row["entities_json"]), selection.work_item_entities
        ):
            continue
        selected.append(row)
    return selected


def _terminal_resume_rows(
    rows: list[dict], dependencies: list[list[int]] | list[tuple[int, int]]
) -> list[dict]:
    """Drop resumable dependencies covered by another resumable endpoint."""
    candidates = {int(row["id"]) for row in rows}
    downstream: dict[int, set[int]] = {}
    for work_item_id, upstream_id in dependencies:
        downstream.setdefault(int(upstream_id), set()).add(int(work_item_id))

    covered: set[int] = set()
    for candidate in candidates:
        pending = list(downstream.get(candidate, ()))
        visited: set[int] = set()
        while pending:
            descendant = pending.pop()
            if descendant in visited:
                continue
            visited.add(descendant)
            if descendant in candidates:
                covered.add(candidate)
                break
            pending.extend(downstream.get(descendant, ()))
    return [row for row in rows if int(row["id"]) not in covered]


def _resume_plan_selection(selection: CoreSelection, rows: list[dict]) -> CoreSelection:
    """Derive the smallest planner selection that can reproduce exact work item keys."""
    entities = [json.loads(row["entities_json"]) for row in rows]
    requested_workflows = set(selection.workflows)
    workflows = tuple(
        dict.fromkeys(
            workflow
            for row in rows
            for workflow in _resume_workflows(row, requested=requested_workflows)
        )
    )
    if not workflows:
        raise ValueError("Resumable work has no registered workflow")
    models = tuple(
        dict.fromkeys(
            f"{entity['task']}/{entity['model']}"
            for row, entity in zip(rows, entities)
            if row["module"] == "contrasts" and entity.get("task") and entity.get("model")
        )
    )
    return replace(
        selection,
        projects=tuple(dict.fromkeys(str(row["project"]) for row in rows)),
        participants=tuple(
            dict.fromkeys(str(row["participant"]) for row in rows if row["participant"])
        ),
        modules=tuple(dict.fromkeys(str(row["module"]) for row in rows)),
        workflows=workflows,
        runs={},
        spaces=tuple(
            dict.fromkeys(str(entity["space"]) for entity in entities if entity.get("space"))
        ),
        smoothing=tuple(
            dict.fromkeys(
                int(entity["smoothing"])
                for entity in entities
                if entity.get("smoothing") is not None
            )
        ),
        models=models,
        model_sets=None,
        analyses=(),
    )


def _resume_workflows(row: dict, *, requested: set[str] | None = None) -> tuple[str, ...]:
    """Return the exact active or latest workflow association for one row."""
    if requested:
        available = set(filter(None, str(row.get("workflow_ids") or "").split(",")))
        return tuple(sorted(requested & available))
    value = (
        row.get("resume_workflow_ids", "")
        if "resume_workflow_ids" in row
        else row.get("workflow_ids", "")
    )
    return tuple(filter(None, str(value).split(",")))


def _resume_targets(
    rows: list[dict], *, requested_workflows: set[str] | None = None
) -> tuple[RegisteredTarget, ...]:
    """Convert status rows into exact planner targets."""
    return tuple(
        RegisteredTarget(
            project=str(row["project"]),
            participant=str(row["participant"]),
            module=str(row["module"]),
            workflow_id=workflow,
            work_item_key=str(row.get("logical_key") or row["work_item_key"]),
            entities=json.loads(row["entities_json"]),
        )
        for row in rows
        # Project-scope work is planned with its request, not per participant.
        if not is_project_scope(row)
        for workflow in _resume_workflows(row, requested=requested_workflows)
    )


def _default_local(args: argparse.Namespace, record: dict) -> bool:
    """Choose local execution when the user did not pass --local or --no-local."""
    if args.no_submit:
        return False
    if record.get("local"):
        return True
    from nro.orchestration.slurm_jobs import slurm_available

    if slurm_available():
        return False
    print("Slurm is unavailable; running one local worker.", file=sys.stderr)
    return True


def _worker_options(args: argparse.Namespace) -> dict:
    """Return the worker supply options sent to the scheduler."""
    return {
        "local": args.local,
        "no_submit": args.no_submit,
        "memory": args.worker_memory,
        "max_memory": args.worker_max_memory,
        "partition": args.partition,
        "account": args.account or None,
        "time": args.worker_time,
        "cpus": args.worker_cpus,
        "long_time": args.long_worker_time,
        "long_cpus": args.long_worker_cpus,
        "worker_idle_timeout": args.worker_idle_timeout,
        "drain_minutes": args.drain_minutes,
        "gpu_concurrency": args.gpu_concurrency,
    }


def build_parser(*, prog: str = "nro.bin.run") -> argparse.ArgumentParser:
    """Construct the run parser without executing the command."""
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    add_core_selection_arguments(
        parser,
        module_choices=MODULES,
        planner_defaults=True,
        default_modules=terminal_modules(),
    )
    from nro.site.configuration import settings

    site, _ = settings()
    add_slurm_arguments(parser, WORKER_GROUPS)
    parser.add_argument(
        "--concurrency",
        type=int,
        default=site["concurrency"],
        help=f"Maximum shared worker concurrency (site default: {site['concurrency']})",
    )
    parser.set_defaults(gpu_concurrency=site["gpu_concurrency"])
    parser.add_argument(
        "--worker-idle-timeout",
        type=int,
        default=site["worker_idle_timeout"],
        metavar="SECONDS",
        help=f"Exit a worker after this many idle seconds (site default: {site['worker_idle_timeout']})",
    )
    parser.add_argument(
        "--drain-minutes",
        type=int,
        default=site["worker_drain_minutes"],
        help="Stop workers from claiming new work this long before wall time",
    )
    parser.add_argument(
        "--local",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Run one worker locally instead of submitting Slurm jobs. By default, "
            "run locally when the installation was set up with --local or Slurm "
            "is unavailable"
        ),
    )
    parser.add_argument(
        "--no-submit",
        action="store_true",
        help="Register and assess the request without starting workers",
    )
    parser.add_argument(
        "--no-inherit",
        action="store_true",
        help="Compute selected work in this development branch without reusing ancestor derivatives",
    )
    parser.add_argument(
        "--repair",
        action="store_true",
        help=(
            "Repair records without new demand; development branches repair their "
            "scientific records, while main repairs the lab-wide scheduler. Asks "
            "before stopping active work"
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume matching queued, stopped, failed, or still-demanded incomplete work; "
            "omitted selectors match all resumable work instead of using new-request defaults"
        ),
    )
    parser.add_argument(
        "--study-analysis",
        metavar="STUDY/ANALYSIS",
        help="Run a study analysis and the upstream work its inputs need",
    )
    parser.add_argument(
        "--study-ref",
        default="main",
        metavar="REF",
        help="Study branch, tag, or commit to plan the analysis from (default: main)",
    )
    parser.add_argument(
        "--retention-level",
        metavar="LEVEL",
        help=(
            "Keep only the WORK intermediates that this retention level keeps, as a "
            "non-negative integer or 'all' (default: 1)"
        ),
    )
    parser.add_argument("--json", action="store_true")
    return parser


def _retention_level(args) -> int | None:
    """Return the requested retention level, or the default level when the flag is absent."""
    from nro.orchestration.retention import DEFAULT_LEVEL, parse_retention_level

    if args.retention_level is None:
        return DEFAULT_LEVEL

    try:
        return parse_retention_level(args.retention_level)
    except ValueError as error:
        raise SystemExit(str(error)) from None


def _plan_study_analysis(args, selection, planner, registry, store):
    """Plan ``--study-analysis`` from a committed study ref."""
    from nro.analysis.layout import StudyError, StudySource, load_analysis, split_analysis_name
    from nro.analysis.manifest import ManifestError
    from nro.orchestration.study_planning import plan_request

    if args.resume or args.module is not None:
        raise SystemExit("--study-analysis cannot be combined with --resume or -m")
    try:
        study, name = split_analysis_name(args.study_analysis)
        analysis = load_analysis(StudySource.at(study, args.study_ref), name)
        return plan_request(
            planner,
            registry,
            analysis,
            store,
            projects=selection.projects,
            participants=selection.participants,
            memory_gb=args.worker_memory,
            max_memory_gb=args.worker_max_memory,
        )
    except (StudyError, ManifestError, ValueError) as error:
        raise SystemExit(str(error)) from error


def main(argv: list[str] | None = None, *, prog: str = "nro.bin.run") -> None:
    """Plan selected work, persist demand, and optionally supply workers.

    argv excludes the executable name; None reads the process arguments.
    prog controls help/error labels. Invalid arguments raise SystemExit.
    """
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser(prog=prog).parse_args(raw_argv)
    _retention_level(args)
    from nro.site import configuration as site

    try:
        slurm_values = apply_slurm_arguments(args, site.settings()[0])
    except ValueError as error:
        raise SystemExit(str(error)) from error

    record = site.installation_record()
    if record.get("mode") in {"shared", "branch"} and not record.get("ready") and not args.repair:
        raise SystemExit("The installation is undergoing setup or maintenance")
    if args.local is None:
        args.local = _default_local(args, record)
    try:
        selection = core_selection(args, apply_planner_defaults=not args.resume)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    bids_root = site.bids_root()
    if args.repair:
        if args.resume:
            raise SystemExit("--repair and --resume are mutually exclusive")
        explicit_selections = {
            "--participant": args.participant,
            "--project": args.project,
            "--module": args.module,
            "--workflow": args.workflow,
            "--lineage": args.lineage,
            "--run": args.run,
            "--space": args.space,
            "--smoothing": args.smoothing,
            "--task": args.task,
            "--contrasts": args.model,
            "--contrasts-set": args.model_set,
            "--froi": args.froi,
            "--froi-set": args.froi_set,
            "--isc": args.isc,
            "--isc-set": args.isc_set,
        }
        supplied = [name for name, value in explicit_selections.items() if value is not None]
        if supplied:
            raise SystemExit(
                "--repair covers all projects and cannot be combined with selection options: "
                + ", ".join(supplied)
            )
        from nro.orchestration.scheduler_implementation import implementation_path

        values = site.settings()[0]
        if record.get("mode") == "branch":
            from nro.orchestration.branch_repair import repair_checkout

            def confirm_repair(activity):
                print(
                    f"Repair will stop {activity['attempts']} active attempt(s) for branch {activity['branch']}. "
                    "Other branches and the shared worker pool remain available.",
                    file=sys.stderr,
                )
                return confirm("Stop these attempts and repair this branch?")

            try:
                result = repair_checkout(
                    Path(values["registry"]), bids_root, site.CHECKOUT, confirm=confirm_repair
                )
            except (ValueError, RuntimeError, OSError) as error:
                raise SystemExit(str(error)) from error
            if args.json:
                print(json.dumps(result, indent=2, sort_keys=True))
            else:
                print(
                    f"Repaired {result['registry']}; restored {result['work_items']} scientific record(s), without demand."
                )
            return
        if implementation_path(Path(values["registry"])).is_file():
            from nro.orchestration.scheduler_repair import repair

            registry = Registry.for_project(
                "",
                bids_root=bids_root,
                registry_path=values["registry"],
                installation_maintenance=True,
            )
            try:
                result = repair(
                    registry,
                    checkout=site.CHECKOUT,
                    confirm=lambda activity: (
                        not (activity["workers"] or activity["submissions"])
                        or _confirm_repair_with_workers(activity)
                    ),
                    allow_release_transition=True,
                )
            except (ValueError, RuntimeError, OSError) as error:
                raise SystemExit(str(error)) from error
            if args.json:
                print(json.dumps(result, indent=2, sort_keys=True))
            else:
                print(
                    f"Repaired {result['registry']}; restored "
                    f"{result['work_items']} scientific record(s), without demand."
                )
            return
        registry = Registry.for_project("", bids_root=bids_root)
        activity = registry.worker_pool_activity(for_repair=True)
        if (activity["workers"] or activity["submissions"]) and not _confirm_repair_with_workers(
            activity
        ):
            raise SystemExit("Registry repair cancelled; no state was changed")
        try:
            shutdown = stop_worker_pool_for_repair(registry)
        except RuntimeError as error:
            raise SystemExit(
                f"Registry was not repaired because the worker pool could not be "
                f"stopped safely: {error}. Worker shutdown remains requested; "
                "resolve any reported allocation and run --repair again."
            ) from error
        if shutdown["cancellation_failures"]:
            print(
                "WARNING: direct Slurm cancellation failed for "
                + "; ".join(shutdown["cancellation_failures"])
                + "; all affected workers nevertheless stopped cooperatively.",
                file=sys.stderr,
            )
        registry.reinitialize()
        inventory = discover_bids_inventory(bids_root)
        registry.replace_bids_inventory(inventory)
        discovery = register_existing_artifacts(
            registry,
            bids_root=bids_root,
            inventory=inventory,
            memory_gb=args.worker_memory,
            max_memory_gb=args.worker_max_memory,
        )
        result = {
            "repaired": True,
            "registry": str(registry.paths.database),
            "projects": list(inventory),
            "participants": sum(len(values) for values in inventory.values()),
            "artifacts": discovery.artifacts,
            "work_items": discovery.work_items,
            "unavailable_artifacts": list(discovery.unavailable),
            "requests": [],
            "submitted_workers": [],
        }
        if args.json:
            print(json.dumps(result, indent=2, sort_keys=True))
        else:
            print(
                f"Repaired {registry.paths.database}; discovered {len(inventory)} "
                f"project(s), {result['participants']} participant(s), and "
                f"{discovery.artifacts} existing artifact(s); registered "
                f"{discovery.work_items} work item(s) including dependencies."
            )
            if discovery.unavailable:
                print(
                    f"Skipped {len(discovery.unavailable)} unavailable "
                    "participant/workflow combination(s).",
                    file=sys.stderr,
                )
        return

    modules = tuple(normalize_module(value) for value in selection.modules)
    if (
        (selection.analyses or selection.models or selection.model_sets)
        and modules
        and "contrasts" not in modules
    ):
        raise SystemExit("--analysis, --contrasts, and --contrasts-set require -m contrasts")
    if (selection.froi or selection.froi_sets) and "froi" not in modules:
        raise SystemExit("--froi and --froi-set require -m froi")
    if (selection.isc or selection.isc_sets) and "isc" not in modules:
        raise SystemExit("--isc and --isc-set require -m isc")
    if (
        modules
        and set(modules).issubset({"anat", "func"})
        and (args.space is not None or args.smoothing is not None)
    ):
        raise SystemExit(
            "--space and --smoothing apply only when the terminal module is "
            "clean, dynconn, microparcellation, networks, or contrasts"
        )
    if set(modules) == {"anat"} and selection.runs:
        raise SystemExit("--run does not apply to the anatomical module")
    if args.concurrency < 1 or args.gpu_concurrency < 1:
        raise SystemExit("--concurrency and --gpu-concurrency must be at least 1")
    if args.drain_minutes < 0 or args.drain_minutes * 60 >= args.worker_time * 60 * 60:
        raise SystemExit("--drain-minutes must be nonnegative and shorter than --worker-time-hours")
    if args.worker_idle_timeout < 1:
        raise SystemExit("--worker-idle-timeout must be at least 1 second")
    from nro.orchestration.scheduler_implementation import implementation_path

    values = site.settings()[0]
    branch_execution = (
        record.get("mode") in {"personal", "shared", "branch"}
        or implementation_path(Path(values["registry"])).is_file()
    )
    if branch_execution and not args.local and os.environ.get("NRO_REMOTE_PLANNER") != "1":
        from nro.orchestration.scheduler_client import command, exchange, startup_notice
        from nro.orchestration.source_snapshots import execution_source_root, source_fingerprint

        control = Path(values["registry"])
        progress = startup_notice("Preparing scheduler request...")
        try:
            endpoint = command(control, bids_root)
            installed_source = record.get("application_digest")
            if installed_source:
                source_digest = str(installed_source)
                source_kind = "installed"
            else:
                source_digest = source_fingerprint(execution_source_root())
                source_kind = "checkout"
            result = exchange(
                endpoint,
                {
                    "operation": "plan_run",
                    "checkout": str(site.CHECKOUT),
                    "request": {
                        "execution": {
                            "kind": source_kind,
                            "digest": source_digest,
                            "site_values": dict(values),
                        },
                        "python": sys.executable,
                        "checkout": str(site.CHECKOUT),
                        "argv": raw_argv,
                    },
                },
                timeout=None,
                require_service=True,
                start_epoch=True,
                progress=progress,
                scheduler_options=scheduler_options(slurm_values),
            )
        finally:
            progress.clear()
        if args.json:
            print(json.dumps(result, indent=2, sort_keys=True))
        else:
            action = "Resumed" if args.resume else "Created"
            print(
                f"{action} {len(result['requests'])} branch request(s); submitted "
                f"{len(result['submitted_workers'])} worker(s)."
            )
            unavailable = result.get("unavailable", ())
            if unavailable:
                print(
                    f"Skipped {len(unavailable)} unavailable participant/module selection(s):",
                    file=sys.stderr,
                )
                for item in unavailable:
                    print(
                        f"  {item['project']}/{subject_label(item['participant'])} "
                        f"{item['module']}: {item['reason']}",
                        file=sys.stderr,
                    )
        return
    inventory = (
        None
        if args.resume and branch_execution
        else discover_bids_inventory(
            bids_root,
            projects=selection.projects,
            participants=selection.participants,
        )
    )
    actual_projects = list(inventory or {})
    if inventory is None:
        projects = list(selection.projects)
    elif selection.projects:
        absent_projects = sorted(set(selection.projects) - set(actual_projects))
        if absent_projects:
            raise SystemExit(
                "No BIDS participants were found in project(s): " + ", ".join(absent_projects)
            )
        projects = list(selection.projects)
    else:
        projects = actual_projects
    if inventory is not None and not projects:
        raise SystemExit(f"No BIDS projects were found under {bids_root}")
    if branch_execution:
        from nro.orchestration.branch_store import BranchStore

        registry = BranchStore(Path(values["registry"])).registry_for_checkout(site.CHECKOUT)
        new_registry = False
    else:
        assert inventory is not None
        registry = Registry.for_project(projects[0], bids_root=bids_root)
        new_registry = not registry.existing_database_path().is_file()
        registry.replace_bids_inventory(inventory)
    if new_registry:
        register_existing_artifacts(
            registry,
            bids_root=bids_root,
            inventory=inventory,
            memory_gb=args.worker_memory,
            max_memory_gb=args.worker_max_memory,
        )
    resumed_rows: list[dict] = []
    requested_resume_workflows: set[str] = set()
    if args.resume:
        requested_resume_workflows = set(selection.workflows)
        if branch_execution:
            from nro.orchestration.scheduler_client import status as scheduler_status

            report = scheduler_status(
                Path(values["registry"]), bids_root, checkout=site.CHECKOUT, mode="cached"
            )
            resumed_rows = _resumable_rows(
                report["rows"], selection, visible_ids=set(report["visible_ids"])
            )
            resumed_rows = _terminal_resume_rows(resumed_rows, report["dependencies"])
        else:
            resumed_rows = _resumable_rows(registry.work_item_status_snapshot(), selection)
        if not resumed_rows:
            raise SystemExit("No registered work matching the selectors is resumable")
        try:
            selection = _resume_plan_selection(selection, resumed_rows)
        except ValueError as error:
            raise SystemExit(str(error)) from error
        projects = list(selection.projects)
        modules = tuple(normalize_module(value) for value in selection.modules)
    store = ConfigStore()
    workflows = {workflow_id: store.resolve(workflow_id) for workflow_id in selection.workflows}
    if not args.resume and args.module is None:
        modules = tuple(
            dict.fromkeys(
                module for workflow in workflows.values() for module in terminal_modules(workflow)
            )
        )
    registered_workflows = {
        workflow_id: registry.register_workflow(workflow)
        for workflow_id, workflow in workflows.items()
    }

    planner = Planner(registry, bids_root=bids_root)
    scientific_revisions = registry.work_item_revisions() if branch_execution else {}
    from nro.engine.stimuli import StimulusAnnotationError

    try:
        if args.study_analysis:
            plan = _plan_study_analysis(args, selection, planner, registry, store)
        elif args.resume:
            plan = planner.plan_registered_targets(
                _resume_targets(
                    resumed_rows,
                    requested_workflows=requested_resume_workflows,
                ),
                workflows=workflows,
                registered_workflows=registered_workflows,
                memory_gb=args.worker_memory,
                max_memory_gb=args.worker_max_memory,
            )
        else:
            from nro.orchestration.anatomical_pins import pin_unique_anatomicals

            # Pins precede planning so the plan's source digest already
            # includes them.
            for pin in pin_unique_anatomicals(
                bids_root=bids_root,
                projects=projects,
                participants=selection.participants,
                workflows=workflows,
                modules=modules,
            ):
                print(f"Pinned anatomical selection in markup: {pin}", file=sys.stderr)
            plan = planner.plan(
                projects=projects,
                requested_participants=selection.participants,
                modules=modules,
                workflows=workflows,
                registered_workflows=registered_workflows,
                selectors=selection.runs,
                spaces=selection.spaces,
                smoothing_levels=selection.smoothing,
                memory_gb=args.worker_memory,
                max_memory_gb=args.worker_max_memory,
                models=selection.models,
                model_sets=selection.model_sets,
                analyses=selection.analyses,
                lineage_ids=selection.lineages,
                froi=selection.froi,
                froi_sets=selection.froi_sets,
                isc=selection.isc,
                isc_sets=selection.isc_sets,
            )
    except StimulusAnnotationError as error:
        # Planning runs in a child process whose stderr becomes the user's
        # error, so exit with the message instead of a traceback.
        raise SystemExit(str(error)) from None
    if selection.participants:
        absent = sorted(set(selection.participants) - plan.present_participants)
        if absent:
            raise SystemExit("No matching BIDS participant(s) were found: " + ", ".join(absent))
    if not plan.requests:
        unavailable = _unavailable_records(plan)
        if unavailable:
            details = "; ".join(
                f"{item['project']}/{subject_label(item['participant'])} {item['module']}: {item['reason']}"
                for item in unavailable
            )
            raise SystemExit(f"No requested work is available: {details}")
        if args.resume:
            raise SystemExit(
                "Registered resumable work no longer matches the current BIDS data and definitions"
            )
        raise SystemExit("The requested project, participant, and run filters matched no work")

    participant_count = plan.participant_count
    planned_projects = plan.projects
    all_work_items = plan.work_items
    matched_participants = {
        project: list(participants) for project, participants in plan.matched_participants.items()
    }
    if branch_execution and args.local and args.no_submit:
        raise SystemExit("--local and --no-submit are mutually exclusive")
    if branch_execution and os.environ.get("NRO_REMOTE_PLANNER") == "1":
        from nro.orchestration.branch_requests import compile_request_entries
        from nro.orchestration.source_snapshots import SourceSnapshot

        source = SourceSnapshot(
            Path(os.environ["NRO_PLANNER_SOURCE_ROOT"]),
            plan.source_digest,
        )
        execution_site = Path(os.environ["NRO_PLANNER_SITE"])
        entries = compile_request_entries(
            registry,
            plan,
            selectors={
                "runs": selection.runs,
                "spaces": list(selection.spaces),
                "smoothing": list(selection.smoothing),
                "models": list(selection.models),
                "analyses": list(selection.analyses),
                "model_sets": list(selection.model_sets or (() if selection.models else ("main",))),
                "froi": list(selection.froi),
                "froi_sets": list(selection.froi_sets or (() if selection.froi else ("main",))),
                "isc": list(selection.isc),
                "isc_sets": list(selection.isc_sets or (() if selection.isc else ("main",))),
            },
            concurrency=args.concurrency,
            partition=args.partition,
            retention_level=_retention_level(args),
            expected_revisions=scientific_revisions,
            inherit=not args.no_inherit,
            source=source,
            site=execution_site,
        )
        print(
            json.dumps(
                {
                    "protocol": 1,
                    "entries": entries,
                    "options": _worker_options(args),
                    "projects": list(planned_projects),
                    "participants": matched_participants,
                    "work_items": len(all_work_items),
                    "unavailable": _unavailable_records(plan),
                    "resumed": len(resumed_rows),
                },
                # The planner service parses this; indentation would force the
                # pure-Python encoder over hundreds of megabytes.
                separators=(",", ":"),
                sort_keys=True,
            )
        )
        return
    if branch_execution:
        from nro.orchestration.branch_requests import (
            RequestAdmissionInterrupted,
            register_requests,
            request_projects,
        )
        from nro.orchestration.scheduler_client import cancel_requests, join_pool, supply

        control = Path(values["registry"])
        projects_by_request = request_projects(plan)
        try:
            request_ids = register_requests(
                registry,
                plan,
                selectors={
                    "runs": selection.runs,
                    "spaces": list(selection.spaces),
                    "smoothing": list(selection.smoothing),
                    "models": list(selection.models),
                    "analyses": list(selection.analyses),
                    "model_sets": list(
                        selection.model_sets or (() if selection.models else ("main",))
                    ),
                    "froi": list(selection.froi),
                    "froi_sets": list(selection.froi_sets or (() if selection.froi else ("main",))),
                    "isc": list(selection.isc),
                    "isc_sets": list(selection.isc_sets or (() if selection.isc else ("main",))),
                },
                concurrency=args.concurrency,
                partition=args.partition,
                retention_level=_retention_level(args),
                expected_revisions=scientific_revisions,
                inherit=not args.no_inherit,
                start_scheduler=not args.no_submit,
                scheduler_options=scheduler_options(slurm_values),
            )
        except RequestAdmissionInterrupted as interrupted:
            _cancel_interrupted_requests(
                cancel_requests,
                control,
                bids_root,
                site.CHECKOUT,
                interrupted.requests,
            )
        requests = tuple(zip(projects_by_request, request_ids, strict=True))
        if not args.no_submit and not args.local:
            # A user who runs work lends their fairshare to the shared pool,
            # including after `nro stop --user`.
            join_pool(control, bids_root)
        try:
            result = supply(
                control,
                bids_root,
                checkout=site.CHECKOUT,
                request_ids=request_ids,
                options=_worker_options(args),
                scheduler_options=scheduler_options(slurm_values),
            )
        except KeyboardInterrupt:
            _cancel_interrupted_requests(
                cancel_requests, control, bids_root, site.CHECKOUT, requests
            )
        result.update(
            requests=request_ids,
            projects=list(planned_projects),
            participants=matched_participants,
            work_items=len(all_work_items),
            unavailable=_unavailable_records(plan),
            resumed=len(resumed_rows),
        )
        if args.json:
            print(json.dumps(result, indent=2, sort_keys=True))
        else:
            action = "Resumed" if args.resume else "Created"
            print(
                f"{action} {len(request_ids)} branch request(s); submitted "
                f"{len(result['submitted_workers'])} worker(s)."
            )
            _report_unavailable(plan)
        return
    if args.no_inherit:
        raise SystemExit("--no-inherit applies only when branch execution is active")
    request_ids = list(
        planner.register_requests(
            plan,
            selectors={
                "runs": selection.runs,
                "spaces": list(selection.spaces),
                "smoothing": list(selection.smoothing),
                "models": list(selection.models),
                "analyses": list(selection.analyses),
                "model_sets": list(selection.model_sets or (() if selection.models else ("main",))),
                "froi": list(selection.froi),
                "froi_sets": list(selection.froi_sets or (() if selection.froi else ("main",))),
                "isc": list(selection.isc),
                "isc_sets": list(selection.isc_sets or (() if selection.isc else ("main",))),
            },
            concurrency=args.concurrency,
            partition=args.partition,
            retention_level=_retention_level(args),
        )
    )
    registered_work_items = registry.work_item_ids(tuple(all_work_items))
    # Reassess the complete active graph before allocating more workers.  A
    # request can make an old upstream derivative stale while a downstream
    # attempt from an earlier request is still executing.  Such an attempt
    # must be stopped before any new allocation proceeds.
    all_states = assess_registry(registry, projects=planned_projects)
    states = {
        work_item_id: all_states[work_item_id] for work_item_id in registered_work_items.values()
    }
    prematurely_running = registry.cancel_attempts_with_stale_upstreams()
    registry.reconcile_requests()
    fresh = sum(state == "fresh" for state, _reason in states.values())
    submitted: list[str] = []
    registry.set_gpu_concurrency(args.gpu_concurrency)
    if args.local and args.no_submit:
        raise SystemExit("--local and --no-submit are mutually exclusive")
    if args.local:
        from nro.orchestration.scheduler_implementation import run_local_worker

        lower_memory = 0
        for tier in memory_tiers(args.worker_memory, args.worker_max_memory):
            if registry.worker_capacity_needed(
                request_id=request_ids[0] if request_ids else None,
                resource_class=GPU_RESOURCE_CLASS,
                memory_gb=tier,
                minimum_memory_gb=lower_memory,
            ):
                raise SystemExit("GPU scientific steps require a scheduled GPU worker")
            lower_memory = tier
        run_local_worker(
            registry,
            memory_gb=args.worker_memory,
            drain_seconds=args.drain_minutes * 60,
            cpus=args.worker_cpus,
        )
    elif not args.no_submit:
        scripts: dict[tuple[str, int], Path] = {}
        for resource_class in SCHEDULABLE_RESOURCE_CLASSES:
            for tier in memory_tiers(args.worker_memory, args.worker_max_memory):
                long_cpu = resource_class == LONG_CPU_RESOURCE_CLASS
                scripts[(resource_class, tier)] = _write_worker_script(
                    registry,
                    bids_root=bids_root,
                    partition=args.partition,
                    account=args.account,
                    hours=args.long_worker_time if long_cpu else args.worker_time,
                    memory_gb=tier,
                    cpus=args.long_worker_cpus if long_cpu else args.worker_cpus,
                    resource_class=resource_class,
                    idle_timeout=args.worker_idle_timeout,
                    drain_seconds=args.drain_minutes * 60,
                )
        for resource_class in SCHEDULABLE_RESOURCE_CLASSES:
            class_submitted: list[str] = []
            lower_memory = 0
            for tier in memory_tiers(args.worker_memory, args.worker_max_memory):
                class_submitted = _submit_workers(
                    registry,
                    request_ids[0],
                    scripts[(resource_class, tier)],
                    tier,
                    resource_class=resource_class,
                    minimum_memory_gb=lower_memory,
                )
                if class_submitted:
                    break
                lower_memory = tier
            submitted.extend(class_submitted)
    result = {
        "requests": request_ids,
        "projects": list(planned_projects),
        "workflows": list(selection.workflows),
        "modules": list(modules),
        "participants": matched_participants,
        "spaces": list(selection.spaces),
        "smoothing": list(selection.smoothing),
        "concurrency": args.concurrency,
        "work_items": len(all_work_items),
        "fresh": fresh,
        "cancel_requested": len(prematurely_running),
        "submitted_workers": submitted,
        "unavailable": _unavailable_records(plan),
        "resumed": len(resumed_rows),
    }
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        action = "Resumed" if args.resume else "Created"
        print(
            f"{action} {len(request_ids)} request(s) for {participant_count} "
            f"project/participant match(es): {len(all_work_items)} work item(s), "
            f"{fresh} already fresh."
        )
        if submitted:
            print(f"Submitted {len(submitted)} worker(s): {', '.join(submitted)}")
        elif not args.local and not args.no_submit:
            print(
                "No new workers submitted; the shared pool already meets the active concurrency limit."
            )
        if prematurely_running:
            print(
                f"Requested cancellation of {len(prematurely_running)} prematurely downstream "
                "work-item attempt(s); their workers will stop only those processes."
            )
        _report_unavailable(plan)

    from nro.orchestration.execution_cache import cleanup_cache

    cleanup_cache(registry)


if __name__ == "__main__":
    main()
