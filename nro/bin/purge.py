"""Remove nro-controlled derivatives and logs within a selected scope."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import yaml

from nro.engine.cli import (
    add_core_selection_arguments,
    confirm,
    core_selection,
    matches_module_lineage,
    page_text,
)
from nro.engine.cli import matches_work_item_selectors as matches_selectors
from nro.orchestration.artifact_ownership import (
    work_item_paths as _work_item_paths,
)
from nro.orchestration.catalog import MODULES, normalize_module
from nro.orchestration.contracts import is_project_scope, subject_label
from nro.orchestration.ownership import (
    remove_empty_ownership_root,
)
from nro.orchestration.purge_paths import (
    _is_removal_within,
    _purge_attempt_logs,
    _purge_inactive_worker_logs,
    _remove_path,
)
from nro.orchestration.registry import Registry, utcnow
from nro.orchestration.retention import removable_work_paths
from nro.orchestration.selection import selected_projects
from nro.orchestration.sql_values import JSON_VALUES, json_values
from nro.site.paths import work_path


@dataclass(frozen=True)
class PurgeResult:
    """Counters and removed-path records accumulated during a purge."""

    projects: int = 0
    work_items: int = 0
    derivative_paths: int = 0
    work_paths: int = 0
    attempt_logs: int = 0
    worker_logs: int = 0

    def add(self, **values: int) -> "PurgeResult":
        """Accumulate another purge result into this mutable report."""
        current = self.__dict__.copy()
        for key, value in values.items():
            current[key] += value
        return PurgeResult(**current)


def _modules(values: Iterable[str] | None) -> set[str]:
    modules: set[str] = set()
    for value in values or ():
        modules.add(normalize_module(value))
    return modules


def _descendant_closure(
    work_item_ids: Iterable[int], dependencies: Iterable[Iterable[int]]
) -> set[int]:
    """Return selected work items and every registered downstream consumer."""
    selected = {int(value) for value in work_item_ids}
    children: dict[int, set[int]] = {}
    for work_item_id, upstream_id in dependencies:
        children.setdefault(int(upstream_id), set()).add(int(work_item_id))
    frontier = set(selected)
    while frontier:
        descendants = {
            child
            for work_item_id in frontier
            for child in children.get(work_item_id, ())
            if child not in selected
        }
        selected.update(descendants)
        frontier = descendants
    return selected


def _markup_exclusion_participants() -> set[tuple[str, str]]:
    """Return the (project, participant) pairs that any markup document excludes paths for."""
    from nro.definitions.markup import MarkupStore

    store = MarkupStore()
    identifiers = {"main"} | {
        path.name.removesuffix("_markup.yml")
        for root in store.roots
        for path in (root / "markup").glob("*_markup.yml")
    }
    return {
        (str(project), str(participant))
        for identifier in sorted(identifiers)
        for project, participants in store.load(identifier).items()
        for participant, record in participants.items()
        if record.get("exclude")
    }


def _excluded_work_item_ids(
    rows: Iterable[dict],
    *,
    bids_root: Path,
    configurations: dict[str, str] | None = None,
) -> set[int]:
    """Identify work items whose recorded raw inputs are now excluded by markup.

    `configurations` maps `module_lineage_id` to resolved configuration YAML.
    Without it, each row must carry `resolved_configuration_yaml`.
    """
    from nro.definitions.markup import MarkupStore

    store = MarkupStore()
    selections = {}
    markup_ids: dict[str, object] = {}
    excluded = set()
    for row in rows:
        lineage = str(row.get("module_lineage_id"))
        if configurations is None or lineage not in markup_ids:
            text = (
                configurations[lineage]
                if configurations is not None
                else row["resolved_configuration_yaml"]
            )
            values = yaml.safe_load(str(text)) or {}
            if not isinstance(values, dict):
                raise ValueError("Recorded module configuration is not a mapping")
            markup_ids[lineage] = values.get("markup")
        markup_id = markup_ids[lineage]
        # A project-scope item reads no raw files; it is purged as a consumer.
        if markup_id is None or is_project_scope(row):
            continue
        key = (str(markup_id), str(row["project"]), str(row["participant"]))
        if key not in selections:
            subject_dir = bids_root / key[1] / f"sub-{key[2]}"
            selections[key] = store.subject(key[0], key[1], subject_dir)
        markup = selections[key]
        if any(markup.is_excluded(Path(path)) for path in json.loads(row["input_paths_json"])):
            excluded.add(int(row["id"]))
    return excluded


def _matches_selection(row: dict, selection) -> bool:
    """Apply ordinary artifact selectors to one purge snapshot row."""
    return not (
        (selection.projects and row["project"] not in selection.projects)
        or (selection.participants and row["participant"] not in selection.participants)
        or (selection.modules and row["module"] not in selection.modules)
        or (
            selection.workflows
            and not set(selection.workflows).intersection(
                str(row.get("workflow_ids") or "").split(",")
            )
        )
        or not matches_module_lineage(
            str(row["module"]), str(row["directory_label"]), selection.lineages
        )
        or not matches_selectors(json.loads(row["entities_json"]), selection.work_item_entities)
    )


def _excluded_selection(
    rows: list[dict],
    dependencies,
    selection,
    *,
    bids_root: Path,
    configurations: dict[str, str] | None = None,
) -> set[int]:
    """Select excluded-source work and force its downstream closure into the purge."""
    return _closure_selection(
        rows,
        dependencies,
        selection,
        _excluded_work_item_ids(rows, bids_root=bids_root, configurations=configurations),
    )


def _closure_selection(
    rows: list[dict], dependencies, selection, root_ids: Iterable[int]
) -> set[int]:
    """Select defective roots and every downstream consumer, narrowed by selectors.

    Selectors choose which affected work items start the purge. Consumers of a
    chosen item are always included, even when they fall outside the selectors.
    """
    affected = _descendant_closure(root_ids, dependencies)
    roots = {
        int(row["id"])
        for row in rows
        if int(row["id"]) in affected and _matches_selection(row, selection)
    }
    return _descendant_closure(roots, dependencies) & affected


def _matching_work_items(
    registry: Registry,
    *,
    participants: Iterable[str],
    modules: set[str],
    workflows: set[str],
    lineages: set[str],
    selectors: dict[str, tuple[str, ...] | None],
) -> list[dict]:
    participant_set = {value.removeprefix("sub-") for value in participants}
    result = []
    for row in registry.work_item_rows():
        if str(row["project"]) != registry.paths.project:
            continue
        if participant_set and str(row["participant"]) not in participant_set:
            continue
        if modules and str(row["module"]) not in modules:
            continue
        if workflows and not workflows.intersection(str(row.get("workflow_ids") or "").split(",")):
            continue
        if not matches_module_lineage(str(row["module"]), str(row["directory_label"]), lineages):
            continue
        entities = json.loads(row["entities_json"])
        if selectors and not matches_selectors(entities, selectors):
            continue
        result.append(row)
    return result


def _local_excluded_selection(
    registry: Registry,
    rows: list[dict],
    selection,
    *,
    bids_root: Path,
) -> set[int]:
    """Resolve excluded-source cleanup for a standalone registry."""
    lineage_ids = {int(row["module_lineage_id"]) for row in rows}
    resolved = {}
    if lineage_ids:
        with registry.connection() as db:
            resolved = {
                int(row["id"]): str(row["resolved_yaml"])
                for row in db.execute(
                    f"SELECT id,resolved_yaml FROM module_lineages WHERE id IN ({JSON_VALUES})",
                    (json_values(sorted(lineage_ids)),),
                )
            }
    enriched = [
        dict(row, resolved_configuration_yaml=resolved[int(row["module_lineage_id"])])
        for row in rows
    ]
    return _excluded_selection(
        enriched,
        registry.work_item_dependencies(),
        selection,
        bids_root=bids_root,
    )


def _active_work_items(registry: Registry, work_item_ids: set[int]) -> list[dict]:
    if not work_item_ids:
        return []
    with registry.connection() as db:
        rows = db.execute(
            f"""SELECT DISTINCT i.project, i.module, i.participant, i.id
                FROM attempts a JOIN work_items i ON i.id=a.work_item_id
                WHERE a.work_item_id IN ({JSON_VALUES})
                  AND a.state IN ('queued', 'running', 'cancel_requested')
                ORDER BY i.project, i.module, i.participant, i.id""",
            (json_values(sorted(work_item_ids)),),
        ).fetchall()
    return [dict(row) for row in rows]


def _active_error(active: list[dict]) -> str:
    rendered = ", ".join(
        f"{work_item['project']}:{work_item['module']}:{subject_label(work_item['participant'])}"
        for work_item in active
    )
    return f"Refusing to purge active derivative attempt(s): {rendered}"


def _purge_work_items(
    planned: list[tuple[Registry, list[dict]]],
    *,
    work_root: Path,
    dry_run: bool,
) -> PurgeResult:
    ids = {int(work_item["id"]) for _registry, work_items in planned for work_item in work_items}
    if dry_run or not ids:
        return _purge_reserved_work_items(planned, work_root=work_root, dry_run=dry_run)
    registry = planned[0][0]
    active = _active_work_items(registry, ids)
    if active:
        raise SystemExit(_active_error(active))
    try:
        with registry.artifact_mutation(ids):
            return _purge_reserved_work_items(planned, work_root=work_root, dry_run=False)
    except RuntimeError as error:
        raise SystemExit(str(error)) from error


def _purge_reserved_work_items(
    planned: list[tuple[Registry, list[dict]]],
    *,
    work_root: Path,
    dry_run: bool,
) -> PurgeResult:
    selected = [
        (registry, work_item) for registry, work_items in planned for work_item in work_items
    ]
    if not selected:
        return PurgeResult()
    work_item_ids = {int(work_item["id"]) for _registry, work_item in selected}
    derivative_count = 0
    work_count = 0
    central_registry = planned[0][0]
    inventories: dict[Path, tuple[Path, ...]] = {}
    # artifact_mutation() fences the selected outputs before this function is
    # called. Keep database transactions short while filesystem removal runs.
    if not dry_run:
        with central_registry.connection() as db:
            active = db.execute(
                f"""SELECT DISTINCT i.project, i.module, i.participant, i.id
                    FROM attempts a JOIN work_items i ON i.id=a.work_item_id
                    WHERE a.work_item_id IN ({JSON_VALUES})
                      AND a.state IN ('queued', 'running', 'cancel_requested')
                    ORDER BY i.project, i.module, i.participant, i.id""",
                (json_values(sorted(work_item_ids)),),
            ).fetchall()
        if active:
            raise SystemExit(_active_error([dict(row) for row in active]))

    for registry, work_item in selected:
        derivatives, work = _work_item_paths(
            work_item,
            registry=registry,
            work_root=work_root,
            inventories=inventories,
        )
        derivative_roots = (
            registry.paths.project_root / "derivatives" / "nro",
            registry.paths.control,
        )
        for path in derivatives:
            prune_root = next(root for root in derivative_roots if _is_removal_within(path, root))
            derivative_count += int(_remove_path(path, dry_run=dry_run, prune_root=prune_root))
        work_root_boundary = work_root / registry.paths.project / "derivatives" / "nro"
        for path in work:
            work_count += int(_remove_path(path, dry_run=dry_run, prune_root=work_root_boundary))

    if not dry_run:
        with central_registry.connection(write=True) as db:
            db.execute(
                f"""UPDATE work_items SET artifact_state='missing', artifact_reason='Purged by user',
                    updated_at=? WHERE id IN ({JSON_VALUES})""",
                (utcnow(), json_values(sorted(work_item_ids))),
            )

    if not dry_run:
        lineage_roots = {
            (
                registry.paths.project_root,
                str(work_item["configuration_class"]),
                str(work_item["directory_label"]),
            )
            for registry, work_item in selected
        }
        for project_root, configuration_class, directory_label in lineage_roots:
            remove_empty_ownership_root(project_root, configuration_class, directory_label)

    return PurgeResult(
        work_items=len(work_item_ids),
        derivative_paths=derivative_count,
        work_paths=work_count,
    )


def _planned_paths(
    planned: list[tuple[Registry, list[dict]]],
    *,
    work_root: Path,
) -> tuple[list[Path], list[Path]]:
    public: set[Path] = set()
    private: set[Path] = set()
    inventories: dict[Path, tuple[Path, ...]] = {}
    for registry, work_items in planned:
        for work_item in work_items:
            derivatives, work = _work_item_paths(
                work_item,
                registry=registry,
                work_root=work_root,
                inventories=inventories,
            )
            for path in derivatives:
                if not path.exists() and not path.is_symlink():
                    continue
                target = private if _is_removal_within(path, registry.paths.control) else public
                target.add(path.absolute())
            private.update(path.absolute() for path in work if path.exists() or path.is_symlink())
    return sorted(public), sorted(private)


def _render_plan(
    public: list[Path],
    private: list[Path],
    *,
    logs_only: bool,
    excluded: bool = False,
    title: str | None = None,
) -> str:
    if title is None:
        title = (
            "Planned purge (excluded sources and downstream consumers)"
            if excluded
            else "Planned purge"
        )
    lines = [title, ""]
    if logs_only:
        lines.append("No derivative paths will be removed; only eligible logs are selected.")
    else:
        for title, paths in (
            ("Public derivative paths", public),
            ("Private WORK/control paths", private),
        ):
            lines.append(f"{title} ({len(paths)}):")
            lines.extend(f"  {path}" for path in paths)
            if not paths:
                lines.append("  (none)")
            lines.append("")
        lines.append(
            "Matching attempt logs and worker logs whose workers are no longer "
            "running will also be removed."
        )
    return "\n".join(lines).rstrip() + "\n"


def _render_work_plan(private: list[Path]) -> str:
    lines = [
        "Planned WORK purge (public derivatives, records, and logs are kept)",
        "",
        f"WORK paths ({len(private)}):",
        *(f"  {path}" for path in private),
    ]
    if not private:
        lines.append("  (none)")
    return "\n".join(lines) + "\n"


def _report_work_purge(args, result: dict, private) -> None:
    payload = {
        "mode": "work-only",
        "retention_level": args.retention_level,
        "dry_run": args.dry_run,
        "work_items": int(result.get("work_items", 0)),
        "work_paths": int(result.get("work_paths", 0)),
        "planned_private_paths": [str(path) for path in sorted(private)],
    }
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return
    verb = "Would remove" if args.dry_run else "Removed"
    print(f"{verb} {payload['work_paths']} WORK path(s) from {payload['work_items']} work item(s).")


def _local_work_purge(args, planned, *, work_root: Path) -> None:
    """Remove only WORK paths of selected work items in a local installation."""
    targets: dict[Path, Path] = {}
    for item_registry, work_items in planned:
        boundary = work_root / item_registry.paths.project / "derivatives" / "nro"
        for work_item in work_items:
            _derivatives, work = _work_item_paths(
                work_item,
                registry=item_registry,
                work_root=work_root,
                include_public=False,
            )
            work = removable_work_paths(
                str(work_item["module"]), work, getattr(args, "retention", 0)
            )
            for path in work:
                if path.exists() or path.is_symlink():
                    targets[path.absolute()] = boundary
    if args.json and not args.force and not args.dry_run:
        raise SystemExit("--json requires --force when purge is not a dry run")
    if not args.json:
        page_text(_render_work_plan(sorted(targets)))
    if not args.force and not args.dry_run and not confirm("Proceed with purge?"):
        print("Purge cancelled.")
        return
    ids = {int(item["id"]) for _registry, items in planned for item in items}
    if ids:
        active = _active_work_items(planned[0][0], ids)
        if active:
            raise SystemExit(_active_error(active))
    removed = sum(
        int(_remove_path(path, dry_run=args.dry_run, prune_root=boundary))
        for path, boundary in sorted(targets.items())
    )
    _report_work_purge(args, {"work_items": len(ids), "work_paths": removed}, sorted(targets))


def build_parser(*, prog: str = "nro.bin.purge") -> argparse.ArgumentParser:
    """Construct the purge parser without executing the command."""
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    add_core_selection_arguments(parser, module_choices=MODULES)
    parser.add_argument("--work-root", default=work_path())
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "-l",
        "--logs",
        action="store_true",
        help="Remove only matching attempt logs and logs from inactive workers",
    )
    mode.add_argument(
        "--cache",
        action="store_true",
        help="Remove unused execution snapshots lab-wide, ignoring selectors",
    )
    mode.add_argument(
        "--excluded",
        action="store_true",
        help=(
            "Remove work using currently excluded BIDS inputs and all of its downstream dependents"
        ),
    )
    parser.add_argument(
        "--work-only",
        action="store_true",
        help=(
            "Remove only WORK intermediates of matching work items, leaving public "
            "derivatives, records, and logs in place"
        ),
    )
    parser.add_argument(
        "--retention-level",
        metavar="LEVEL",
        help=(
            "Keep the WORK intermediates that LEVEL keeps. LEVEL is a non-negative "
            "integer or 'all'; 0 keeps no intermediates. Without --work-only, only "
            "levels below 'all' are supported"
        ),
    )
    parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Proceed without interactive confirmation",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser


def _purge_cache(args) -> None:
    from nro.orchestration.execution_cache import CacheCollection, collect_cache
    from nro.orchestration.scheduler_client import maintenance
    from nro.orchestration.scheduler_implementation import implementation_path
    from nro.site.configuration import CHECKOUT, installation_record, settings

    values = settings()[0]
    bids_root = Path(values["bids"]).resolve()
    remote = (
        installation_record().get("mode") in {"personal", "shared", "branch"}
        or implementation_path(Path(values["registry"])).is_file()
    )
    registry = None if remote else Registry.for_project("", bids_root=bids_root)

    def collect(*, dry_run=False, approved=None):
        if not remote:
            return collect_cache(registry, dry_run=dry_run, approved=approved)
        result = maintenance(
            Path(values["registry"]),
            bids_root,
            checkout=CHECKOUT,
            operation="cache",
            dry_run=dry_run,
            approved=None if approved is None else list(map(str, approved)),
        )
        return CacheCollection(
            tuple(map(Path, result["paths"])),
            tuple(map(Path, result["retained"])),
            result["reason"],
        )

    if args.json and not args.force and not args.dry_run:
        raise SystemExit("--json requires --force when purge is not a dry run")
    preview = collect(dry_run=True)
    if not args.json:
        report = [
            "Execution cache purge (all projects; artifact selectors are ignored).",
            *(str(path) for path in preview.paths),
        ]
        if preview.reason:
            report.append(f"Cache retained: {preview.reason}.")
        elif not preview.paths:
            report.append("No unused cache entries to remove.")
        page_text("\n".join(report) + "\n")
    if not args.dry_run and preview.paths and not args.force and not confirm("Proceed with purge?"):
        print("Purge cancelled.")
        return
    result = preview if args.dry_run else collect(approved=preview.paths)
    payload = dict(
        mode="cache",
        dry_run=args.dry_run,
        paths=[str(path) for path in result.paths],
        retained=[str(path) for path in result.retained],
        reason=result.reason,
    )
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        verb = "Would purge" if args.dry_run else "Purged"
        print(
            f"{verb} {len(result.paths)} execution cache entries; retained {len(result.retained)}."
        )
        if result.reason:
            print(f"Cleanup deferred: {result.reason}.")


def _branch_purge(
    args,
    selection,
    *,
    values: dict,
    checkout: Path,
    defect_roots: Callable[[list[dict]], set[int]] | None = None,
    title: str | None = None,
) -> None:
    """Purge owned work through the central scheduler.

    `defect_roots` receives the owned work-item snapshot rows and returns the
    IDs of defective work items. When given, the purge covers those items that
    match `selection` and all of their downstream consumers, as `--excluded`
    does for excluded inputs. `title` replaces the heading of the preview.
    """
    from types import SimpleNamespace

    from nro.orchestration.execution_context import ExecutionContext
    from nro.orchestration.scheduler_client import maintenance

    bids_root = Path(values["bids"]).resolve()
    work_root = Path(args.work_root).resolve()
    if work_root != Path(values["work"]).resolve():
        raise SystemExit(
            "Branch purge uses the shared WORK root and maps output paths automatically"
        )
    control = Path(values["registry"])
    # Only participants with markup exclusions can own excluded-source work, so
    # --excluded reads just their rows plus the dependency edges.
    excluded_participants = (
        sorted(map(list, _markup_exclusion_participants())) if args.excluded else None
    )
    snapshot = maintenance(
        control,
        bids_root,
        checkout=checkout,
        operation="purge_snapshot",
        include_scientific_inputs=args.excluded,
        selection_only=True,
        participants=excluded_participants,
    )
    if defect_roots is not None:
        excluded_ids = _closure_selection(
            snapshot["rows"],
            snapshot.get("dependencies", ()),
            selection,
            defect_roots(snapshot["rows"]),
        )
    elif args.excluded:
        excluded_ids = _excluded_selection(
            snapshot["rows"],
            snapshot.get("dependencies", ()),
            selection,
            bids_root=bids_root,
            configurations=snapshot.get("lineage_configurations"),
        )
    else:
        excluded_ids = None
    if args.excluded:
        # Downstream consumers may lie outside the snapshot's participants; the
        # second snapshot reads them and keeps only work this branch owns.
        selected_ids = set(excluded_ids)
    else:
        selected_ids = {
            int(row["id"])
            for row in snapshot["rows"]
            if (
                int(row["id"]) in excluded_ids
                if excluded_ids is not None
                else _matches_selection(row, selection)
            )
        }
    snapshot = (
        maintenance(
            control,
            bids_root,
            checkout=checkout,
            operation="purge_snapshot",
            work_item_ids=sorted(selected_ids),
        )
        if selected_ids
        else {"rows": []}
    )
    plan, public, private, projects = [], set(), set(), set()
    for row in snapshot["rows"]:
        if not args.logs and row["attempt_state"] in {"queued", "running", "cancel_requested"}:
            raise SystemExit(_active_error([row]))
        context = ExecutionContext.from_dict(row["execution_context"])
        facade = SimpleNamespace(
            paths=SimpleNamespace(
                project=row["project"],
                control=control,
                project_root=context.paths.output_project(row["project"]),
            )
        )
        derivatives, work = (
            ([], [])
            if args.logs
            else _work_item_paths(
                row, registry=facade, work_root=context.paths.private_project(row["project"]).parent
            )
        )
        if args.work_only:
            derivatives = []
            work = removable_work_paths(str(row["module"]), work, getattr(args, "retention", 0))
        derivatives = [path for path in derivatives if path.exists() or path.is_symlink()]
        work = [path for path in work if path.exists() or path.is_symlink()]
        public.update(path for path in derivatives if not path.is_relative_to(control))
        private.update(path for path in derivatives if path.is_relative_to(control))
        private.update(work)
        projects.add(row["project"])
        plan.append(
            dict(
                id=row["id"],
                token=row["purge_token"],
                public=list(map(str, derivatives)),
                private=list(map(str, work)),
            )
        )
    if args.json and not args.force and not args.dry_run:
        raise SystemExit("--json requires --force when purge is not a dry run")
    if not args.json:
        page_text(
            _render_work_plan(sorted(private))
            if args.work_only
            else _render_plan(
                sorted(public),
                sorted(private),
                logs_only=args.logs,
                excluded=args.excluded,
                title=title,
            )
        )
    if not args.force and not args.dry_run and not confirm("Proceed with purge?"):
        print("Purge cancelled.")
        return
    result = maintenance(
        control,
        bids_root,
        checkout=checkout,
        operation="purge",
        plan=plan,
        logs_only=args.logs,
        dry_run=args.dry_run,
        **({"work_only": True} if args.work_only else {}),
    )
    if args.work_only:
        _report_work_purge(args, result, private)
        return
    result.update(
        projects=len(projects),
        mode=(
            "logs"
            if args.logs
            else "excluded"
            if args.excluded
            else "defect"
            if defect_roots is not None
            else "all"
        ),
        dry_run=args.dry_run,
        planned_public_paths=list(map(str, sorted(public))),
        planned_private_paths=list(map(str, sorted(private))),
    )
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        verb = "Would purge" if args.dry_run else "Purged"
        print(
            f"{verb} {result['work_items']} work item(s), {result['derivative_paths']} derivative/control paths, "
            f"{result['work_paths']} WORK paths, and {result['attempt_logs'] + result['worker_logs']} logs."
        )
        retained = int(result.get("retained_dependency_records", 0))
        if retained:
            modules = result.get("retained_dependency_modules", {})
            details = ", ".join(f"{module} ({count})" for module, count in sorted(modules.items()))
            suffix = f": {details}" if details else ""
            print(
                f"Retained {retained} scheduler record(s) because unselected downstream "
                f"work still depends on them{suffix}. Include those modules in the purge "
                "selection to remove the retained records."
            )


def main(argv: list[str] | None = None, *, prog: str = "nro.bin.purge") -> None:
    """Preview and optionally delete selected owned artifacts and logs.

    argv excludes the executable name; None reads the process arguments.
    prog controls help/error labels. Invalid arguments raise SystemExit.
    """
    parser = build_parser(prog=prog)
    args = parser.parse_args(argv)
    if (args.work_only or args.retention_level is not None) and (args.logs or args.cache):
        parser.error("--work-only and --retention-level cannot be combined with --logs or --cache")
    if args.retention_level is not None:
        from nro.orchestration.retention import keeps_all, parse_retention_level

        try:
            level = parse_retention_level(args.retention_level)
        except ValueError as error:
            parser.error(str(error))
        if keeps_all(level):
            if args.work_only:
                print("Retention level keeps every intermediate; nothing to remove.")
                return
            # Removing public derivatives also removes the step contracts that
            # kept intermediates would need, so they could not be reused.
            raise SystemExit(
                "Keeping intermediates while purging public derivatives is not supported "
                "yet; add --work-only or choose a lower retention level"
            )
        if level > 0 and not args.work_only:
            raise SystemExit(
                "Keeping intermediates while purging public derivatives is not supported "
                "yet; add --work-only or choose retention level 0"
            )
    args.retention = 0 if args.retention_level is None else level
    if args.cache:
        _purge_cache(args)
        return
    try:
        selection = core_selection(args)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    from nro.orchestration.scheduler_implementation import implementation_path
    from nro.site.configuration import CHECKOUT, installation_record, settings

    values = settings()[0]
    if (
        installation_record().get("mode") in {"personal", "shared", "branch"}
        or implementation_path(Path(values["registry"])).is_file()
    ):
        _branch_purge(args, selection, values=values, checkout=CHECKOUT)
        return
    bids_root = Path(values["bids"]).resolve()
    work_root = Path(args.work_root).expanduser().resolve()
    selectors = selection.work_item_entities
    modules = _modules(selection.modules)
    projects = selected_projects(bids_root, selection.projects)
    if not projects:
        raise SystemExit("No nro projects found in the central registry")

    planned: list[tuple[Registry, list[dict]]] = []
    for project in projects:
        registry = Registry.for_project(project, bids_root=bids_root)
        if args.excluded:
            rows = [
                row
                for row in registry.work_item_rows()
                if str(row["project"]) == registry.paths.project
            ]
            selected_ids = _local_excluded_selection(
                registry,
                rows,
                selection,
                bids_root=bids_root,
            )
            work_items = [row for row in rows if int(row["id"]) in selected_ids]
        else:
            work_items = _matching_work_items(
                registry,
                participants=selection.participants,
                modules=modules,
                workflows=set(selection.workflows),
                lineages=set(selection.lineages),
                selectors=selectors,
            )
        planned.append((registry, work_items))

    selected_work_item_ids = {
        int(work_item["id"]) for _registry, work_items in planned for work_item in work_items
    }
    central_registry = planned[0][0]
    if not args.logs:
        active = _active_work_items(central_registry, selected_work_item_ids)
        if active:
            raise SystemExit(_active_error(active))

    public_paths, private_paths = (
        ([], []) if args.logs else _planned_paths(planned, work_root=work_root)
    )
    if args.work_only:
        _local_work_purge(args, planned, work_root=work_root)
        return
    report = _render_plan(
        public_paths,
        private_paths,
        logs_only=args.logs,
        excluded=args.excluded,
    )
    if args.json:
        if not args.force and not args.dry_run:
            raise SystemExit("--json requires --force when purge is not a dry run")
    else:
        page_text(report)
    if not args.force and not args.dry_run and not confirm("Proceed with purge?"):
        print("Purge cancelled.")
        return

    total = PurgeResult(projects=len(projects))
    if not args.logs:
        result = _purge_work_items(planned, work_root=work_root, dry_run=args.dry_run)
        total = total.add(
            work_items=result.work_items,
            derivative_paths=result.derivative_paths,
            work_paths=result.work_paths,
        )
    total = total.add(
        attempt_logs=_purge_attempt_logs(
            central_registry,
            work_item_ids=selected_work_item_ids,
            dry_run=args.dry_run,
        ),
        worker_logs=_purge_inactive_worker_logs(central_registry, dry_run=args.dry_run),
    )

    payload = total.__dict__ | {
        "mode": "logs" if args.logs else "excluded" if args.excluded else "all",
        "dry_run": args.dry_run,
        "planned_public_paths": [str(path) for path in public_paths],
        "planned_private_paths": [str(path) for path in private_paths],
    }
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        verb = "Would purge" if args.dry_run else "Purged"
        if not args.logs:
            print(
                f"{verb} {total.work_items} work item(s): "
                f"{total.derivative_paths} derivative/control "
                f"path(s), {total.work_paths} WORK path(s), {total.attempt_logs} attempt log(s), "
                f"and {total.worker_logs} inactive worker log(s)."
            )
        else:
            print(
                f"{verb} {total.attempt_logs} inactive attempt log(s) and "
                f"{total.worker_logs} inactive Slurm worker log(s); active logs were preserved."
            )


if __name__ == "__main__":
    main()
