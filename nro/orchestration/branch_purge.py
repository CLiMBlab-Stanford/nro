"""Validate branch-selected deletion paths against central ownership and readers."""

import bisect
import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Callable, Iterable

from nro.definitions.store import fingerprint
from nro.orchestration.branch_store import BranchStore
from nro.orchestration.branches import BranchPaths
from nro.orchestration.execution_context import ExecutionContext
from nro.orchestration.purge_paths import (
    _entry_location,
    _is_removal_within,
    _purge_attempt_logs,
    _purge_inactive_worker_logs,
    _remove_path,
)
from nro.orchestration.registry import Registry, utcnow
from nro.orchestration.sql_values import JSON_VALUES, json_values
from nro.orchestration.work_item_payloads import EXECUTION_ROWS, WORK_ITEM_ROWS


def _receipt_rows(
    registry,
    work_item_ids: set[int],
    *,
    registry_id: str,
) -> dict[int, dict]:
    """Return the location metadata needed to remove ownership receipts."""
    if not work_item_ids:
        return {}
    with registry.connection() as db:
        rows = db.execute(
            f"""SELECT i.id,i.project,i.module,i.work_item_key,i.output_root,
                       lineage.configuration_class,lineage.directory_label,
                       COALESCE(branch.logical_key,execution.logical_key) AS logical_key
                FROM work_items i
                JOIN module_lineages lineage ON lineage.id=i.module_lineage_id
                LEFT JOIN branch_work_items branch
                  ON branch.work_item_id=i.id AND branch.registry_id=?
                LEFT JOIN work_item_execution execution ON execution.work_item_id=i.id
                WHERE i.id IN ({JSON_VALUES})""",
            (registry_id, json_values(sorted(work_item_ids))),
        ).fetchall()
    return {int(row["id"]): dict(row) for row in rows}


def _selected_rows(db, table: str, key: str, work_item_ids: set[int]):
    """Read selected work-item rows without scanning a complete registry table."""
    if not work_item_ids:
        return []
    # The work-item and execution tables keep their documents beside them.
    selection = {
        ("work_items", "id"): WORK_ITEM_ROWS + " WHERE item.id",
        ("work_item_execution", "work_item_id"): EXECUTION_ROWS + " WHERE execution.work_item_id",
    }.get((table, key), f"SELECT * FROM {table} WHERE {key}")
    return db.execute(
        f"{selection} IN ({JSON_VALUES})",
        (json_values(sorted(work_item_ids)),),
    ).fetchall()


def _receipt_location(
    row: dict,
    context: ExecutionContext,
) -> tuple[Path, tuple[Path, str, str]]:
    """Resolve one receipt and the lineage root that owns it."""
    from nro.orchestration.ownership import analysis_ownership_root, work_item_record_path

    project_root = context.paths.output_project(str(row["project"]))
    configuration_class = str(row["configuration_class"])
    directory_label = str(row["directory_label"])
    owner = (
        analysis_ownership_root(Path(str(row["output_root"])))
        if configuration_class == "analyses"
        else None
    )
    path = work_item_record_path(
        project_root,
        configuration_class,
        directory_label,
        str(row["module"]),
        str(row["logical_key"] or row["work_item_key"]),
        root=owner,
    )
    return path, (project_root, configuration_class, directory_label)


def _protected_output_index(paths) -> tuple[frozenset[str], tuple[str, ...]]:
    """Resolve protected outputs once and index them for ancestor queries."""
    exact = frozenset(str(_entry_location(Path(path))) for path in paths)
    return exact, tuple(sorted(exact))


def _contains_protected_output(
    path: Path,
    index: tuple[frozenset[str], tuple[str, ...]],
) -> bool:
    """Return whether deleting path would remove an indexed protected output."""
    exact, ordered = index
    resolved = str(_entry_location(path))
    if resolved in exact:
        return True
    prefix = resolved if resolved == os.sep else resolved + os.sep
    position = bisect.bisect_left(ordered, prefix)
    return position < len(ordered) and ordered[position].startswith(prefix)


def token(row: dict, context_json: str | None) -> str:
    """Bind confirmation to the selected generation, storage paths, and contract."""
    return fingerprint(
        {
            key: row[key]
            for key in (
                "artifact_fingerprint",
                "current_generation",
                "output_root",
                "output_prefix",
            )
        }
        | {"context": context_json}
    )


def snapshot(
    registry,
    *,
    checkout: Path,
    site_values: dict,
    include_scientific_inputs: bool = False,
    work_item_ids: set[int] | None = None,
    participants: Iterable[Iterable[str]] | None = None,
    selection_only: bool = False,
) -> dict:
    """Return owned work items and the facts needed to select safe deletions.

    `participants` limits the rows to the given (project, participant) pairs.
    The dependency edges are then not limited, so that callers can follow
    downstream consumers outside those participants and read them with a later
    `work_item_ids` snapshot. With `include_scientific_inputs`, the resolved
    configuration of each lineage is returned once under
    `lineage_configurations`, keyed by `module_lineage_id`.
    """
    topology = BranchStore(registry.paths.control).read().topology
    name = topology.require_checkout(checkout)
    owner = topology.records[name].registry_id
    paths = BranchPaths(name, *(Path(site_values[key]) for key in ("bids", "work", "development")))
    if not registry.existing_database_path().is_file():
        return {"rows": [], "dependencies": [], "branch": name}
    with registry.connection() as db:
        selected_ids = None if work_item_ids is None else {int(value) for value in work_item_ids}
        where = ""
        parameters: tuple[str, ...] = ()
        pairs = (
            None
            if participants is None
            else {(str(project), str(participant)) for project, participant in participants}
        )
        if selected_ids is not None:
            if not selected_ids:
                return {"rows": [], "dependencies": [], "branch": name}
            where = f"WHERE item.id IN ({JSON_VALUES})"
            parameters = (json_values(sorted(selected_ids)),)
        elif pairs is not None:
            if not pairs:
                return {"rows": [], "dependencies": [], "branch": name}
            where = f"WHERE item.project IN ({JSON_VALUES}) AND item.participant IN ({JSON_VALUES})"
            parameters = (
                json_values(sorted({project for project, _ in pairs})),
                json_values(sorted({participant for _, participant in pairs})),
            )
        report = [
            dict(row)
            for row in db.execute(
                f"""
                WITH latest_attempt AS (
                    SELECT attempt.work_item_id, attempt.state
                    FROM attempts attempt
                    WHERE attempt.id=(
                        SELECT MAX(candidate.id)
                        FROM attempts candidate
                        WHERE candidate.work_item_id=attempt.work_item_id
                    )
                ),
                request_workflows AS (
                    SELECT link.work_item_id,
                           GROUP_CONCAT(DISTINCT workflow.workflow_id) AS workflow_ids
                    FROM request_work_items link
                    JOIN requests request ON request.id=link.request_id
                    JOIN workflow_revisions workflow
                      ON workflow.id=request.workflow_revision_id
                    GROUP BY link.work_item_id
                )
                SELECT item.id,item.work_item_key,item.module,item.module_lineage_id,
                       item.project,item.participant,item.entities_json,item.artifact_state,
                       item.current_generation,item.revision_fingerprint,
                       item.artifact_fingerprint,payload.input_paths_json,item.output_root,
                       item.output_prefix,item.expected_outputs_json,
                       lineage.config_id, lineage.directory_label,
                       lineage.lineage_fingerprint, lineage.configuration_class,
                       attempt.state AS attempt_state, requests.workflow_ids
                FROM work_items item
                JOIN work_item_payloads payload ON payload.work_item_id=item.id
                JOIN module_lineages lineage ON lineage.id=item.module_lineage_id
                LEFT JOIN latest_attempt attempt ON attempt.work_item_id=item.id
                LEFT JOIN request_workflows requests ON requests.work_item_id=item.id
                {where}
                ORDER BY item.participant, item.module, item.work_item_key
                """,
                parameters,
            )
        ]
        if pairs is not None:
            report = [row for row in report if (row["project"], row["participant"]) in pairs]
        report_ids = {int(row["id"]) for row in report}
        execution = {
            row["work_item_id"]: dict(row)
            for row in _selected_rows(
                db,
                "work_item_execution",
                "work_item_id",
                report_ids,
            )
        }
        ownership = {
            row["work_item_id"]: dict(row)
            for row in _selected_rows(
                db,
                "branch_work_items",
                "work_item_id",
                report_ids,
            )
            if row["registry_id"] == owner
        }
        configurations = {}
        if include_scientific_inputs and report:
            lineage_ids = {int(row["module_lineage_id"]) for row in report}
            configurations = {
                str(row["id"]): str(row["resolved_yaml"])
                for row in db.execute(
                    f"SELECT id,resolved_yaml FROM module_lineages WHERE id IN ({JSON_VALUES})",
                    (json_values(sorted(lineage_ids)),),
                )
            }
        dependency_query = "SELECT work_item_id,upstream_work_item_id FROM work_item_dependencies"
        dependency_parameters: tuple[str, ...] = ()
        if selected_ids is not None:
            dependency_query += (
                f" WHERE work_item_id IN ({JSON_VALUES})"
                f" AND upstream_work_item_id IN ({JSON_VALUES})"
            )
            dependency_parameters = parameters + parameters
        dependencies = [
            [int(row["work_item_id"]), int(row["upstream_work_item_id"])]
            for row in db.execute(dependency_query, dependency_parameters)
        ]
    rows = []
    for row in report:
        item = execution.get(row["id"])
        branch_item = ownership.get(row["id"])
        if branch_item is None and (
            name != "main" or item is not None and item["registry_id"] != owner
        ):
            continue
        encoded = (
            item["context_json"] if item is not None and item["registry_id"] == owner else None
        )
        context = (
            ExecutionContext.from_dict(json.loads(encoded))
            if encoded
            else ExecutionContext(paths, row["project"], row["work_item_key"], ())
        )
        payload = dict(row)
        if not selection_only:
            payload.update(
                execution_context=context.as_dict(),
                purge_token=token(row, encoded),
            )
        rows.append(payload)
    if pairs is None:
        owned_ids = {int(row["id"]) for row in rows}
        dependencies = [
            [work_item_id, upstream_id]
            for work_item_id, upstream_id in dependencies
            if work_item_id in owned_ids and upstream_id in owned_ids
        ]
    result = {"rows": rows, "dependencies": dependencies, "branch": name}
    if include_scientific_inputs:
        result["lineage_configurations"] = configurations
    return result


def purge(
    registry,
    *,
    checkout: Path,
    site_values: dict,
    plan: list[dict],
    logs_only: bool,
    dry_run: bool,
    progress: Callable[[str, int, int], None] | None = None,
    work_only: bool = False,
) -> dict:
    """Delete confirmed owned paths after fencing all affected readers.

    The branch computes paths using its own module definitions. Central code
    checks ownership, generation, overlap, and shutdown before removing them.
    It never interprets a branch's module catalog.

    With `work_only`, the plan may name only private WORK paths. Those paths
    are removed under the same fence, but public derivatives, artifact states,
    demand, logs, and scheduler records are left unchanged.
    """
    view = snapshot(registry, checkout=checkout, site_values=site_values)
    owned = {row["id"]: row for row in view["rows"]}
    ids = {item["id"] for item in plan}
    if len(ids) != len(plan) or not ids <= owned.keys():
        raise ValueError("Purge includes duplicate, inherited, or foreign work items")
    for item in plan:
        if item["token"] != owned[item["id"]]["purge_token"]:
            raise ValueError("Purge targets changed; generate and confirm a new report")
        if logs_only and (item["public"] or item["private"]):
            raise ValueError("Log-only purge cannot delete derivative paths")
        if work_only and item["public"]:
            raise ValueError("A WORK-only purge cannot delete public derivative paths")
    if work_only and logs_only:
        raise ValueError("A WORK-only purge cannot also be log-only")

    deletable_ids, _retained_ids = registry.purge_record_partition(ids)
    topology = BranchStore(registry.paths.control).read().topology
    branch = topology.require_checkout(checkout)
    owner = topology.records[branch].registry_id
    receipt_rows = _receipt_rows(
        registry,
        ids | set(deletable_ids),
        registry_id=owner,
    )
    receipt_locations = {
        work_item_id: _receipt_location(
            row,
            ExecutionContext.from_dict(owned[work_item_id]["execution_context"]),
        )
        for work_item_id, row in receipt_rows.items()
    }
    receipt_paths = {path for path, _root in receipt_locations.values()}

    def report(phase: str, completed: int, total: int) -> None:
        if progress is not None:
            progress(phase, completed, total)

    def validate(db, *, phase: str):
        report(phase, 0, len(plan))
        rows = {row["id"]: dict(row) for row in _selected_rows(db, "work_items", "id", ids)}
        executions = {
            row["work_item_id"]: row["context_json"]
            for row in _selected_rows(
                db,
                "work_item_execution",
                "work_item_id",
                ids,
            )
        }
        if rows.keys() != ids:
            raise ValueError("Purge targets changed; generate and confirm a new report")
        protected = (
            _protected_output_index(
                path
                for row in db.execute("SELECT id,expected_outputs_json FROM work_items")
                if row["id"] not in ids
                for path in json.loads(row["expected_outputs_json"])
            )
            if not logs_only
            else (frozenset(), ())
        )
        for position, item in enumerate(plan, start=1):
            row = rows[item["id"]]
            if token(row, executions.get(item["id"])) != item["token"]:
                raise ValueError("Purge targets changed; generate and confirm a new report")
            context = ExecutionContext.from_dict(owned[item["id"]]["execution_context"])
            for raw in (*item["public"], *item["private"]):
                path = Path(raw)
                if not path.is_absolute() or ".." in path.parts:
                    raise ValueError("Purge paths must be normalized and absolute")
                context.require_removal(path)
                if _contains_protected_output(path, protected):
                    raise ValueError(
                        "Purge would remove another registered work item; narrow the paths or expand the selection"
                    )
            if position % 100 == 0 or position == len(plan):
                report(phase, position, len(plan))

    with registry.connection() as db:
        validate(db, phase="Validating purge selection")
    counts = {"work_items": len(ids), "derivative_paths": 0, "work_paths": 0}
    if not logs_only:
        from contextlib import nullcontext

        if work_only and not dry_run:
            # Public artifacts stay valid, so their consumers are not fenced.
            # Only attempts of the selected work items can write these paths.
            from nro.orchestration import dependency_state

            with registry.connection() as db:
                if db.execute(
                    f"SELECT 1 FROM attempts WHERE work_item_id IN ({JSON_VALUES}) "
                    f"AND state IN {dependency_state.ACTIVE}",
                    (json_values(sorted(ids)),),
                ).fetchone():
                    raise ValueError("Stop target attempts before purging their WORK paths")
        with (
            nullcontext() if dry_run or work_only else registry.artifact_mutation(ids)
        ):
            with registry.connection() as db:
                validate(db, phase="Revalidating purge selection")
            groups = []
            for kind, counter in (("public", "derivative_paths"), ("private", "work_paths")):
                targets: dict[Path, Path] = {}
                for item in plan:
                    context = ExecutionContext.from_dict(owned[item["id"]]["execution_context"])
                    project = owned[item["id"]]["project"]
                    roots = (
                        (
                            context.paths.output_project(project) / "derivatives",
                            registry.paths.control,
                            *(
                                (context.paths.output_studies,)
                                if context.paths.studies is not None
                                else ()
                            ),
                        )
                        if kind == "public"
                        else (context.paths.private_project(project) / "derivatives",)
                    )
                    for raw in item[kind]:
                        path = Path(raw)
                        if path in receipt_paths:
                            continue
                        targets[path] = next(
                            root for root in roots if _is_removal_within(path, root)
                        )
                groups.append((counter, targets))
            planned_receipts = {
                receipt_locations[work_item_id][0]
                for work_item_id in deletable_ids
                if work_item_id in receipt_locations
                and (
                    receipt_locations[work_item_id][0].exists()
                    or receipt_locations[work_item_id][0].is_symlink()
                )
            }
            if work_only:
                planned_receipts = set()
            total_paths = sum(len(targets) for _counter, targets in groups) + len(planned_receipts)
            completed_paths = 0
            report("Removing artifact paths", 0, total_paths)
            for counter, targets in groups:
                for path in sorted(targets, key=lambda value: len(value.parts)):
                    counts[counter] += int(
                        _remove_path(
                            path,
                            dry_run=dry_run,
                            prune_root=targets[path],
                        )
                    )
                    completed_paths += 1
                    if completed_paths % 25 == 0 or completed_paths == total_paths:
                        report("Removing artifact paths", completed_paths, total_paths)
            if work_only:
                pass
            elif dry_run:
                counts["derivative_paths"] += len(planned_receipts)
                completed_paths += len(planned_receipts)
                if planned_receipts:
                    report("Removing artifact paths", completed_paths, total_paths)
            else:
                with registry.connection(write=True) as db:
                    db.executemany(
                        "UPDATE work_items SET artifact_state='missing',artifact_reason='Purged by user',updated_at=? WHERE id=?",
                        [(utcnow(), work_item_id) for work_item_id in ids],
                    )
                    from nro.orchestration.registry_work_items import cancel_purged_demand

                    counts["demand_links"] = cancel_purged_demand(db, ids, now=utcnow())
    if work_only:
        return counts
    from nro.orchestration.control_paths import ControlPaths

    scoped = Registry(
        replace(
            registry.paths,
            events=ControlPaths(registry.paths.control).branch(view["branch"]) / "events",
        )
    )
    report("Removing logs", 0, 1)
    counts["attempt_logs"] = _purge_attempt_logs(scoped, work_item_ids=ids, dry_run=dry_run)
    counts["worker_logs"] = _purge_inactive_worker_logs(registry, dry_run=dry_run)
    report("Removing logs", 1, 1)
    if not logs_only and not dry_run:
        from nro.orchestration.ownership import lineage_root, remove_empty_ownership_root

        deleted, retained = registry.forget_purged_work_items_detailed(ids)
        for work_item_id in deleted:
            location = receipt_locations.get(work_item_id)
            if location is None or location[0] not in planned_receipts:
                continue
            path, root = location
            analysis = root[1] == "analyses"
            counts["derivative_paths"] += int(
                _remove_path(
                    path,
                    dry_run=False,
                    # An analysis receipt lives in .nro below its project results.
                    prune_root=path.parents[3] if analysis else lineage_root(*root),
                )
            )
            completed_paths += 1
        for work_item_id in deleted:
            location = receipt_locations.get(work_item_id)
            if location is not None and location[1][1] != "analyses":
                remove_empty_ownership_root(*location[1])
        if planned_receipts:
            report("Removing artifact paths", completed_paths, total_paths)
        counts["scheduler_records"] = len(deleted)
        counts["retained_dependency_records"] = len(retained)
        counts["retained_dependency_modules"] = registry.retained_dependency_modules(retained)
    return counts
