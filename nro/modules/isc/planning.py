"""Planner-facing construction of intersubject-correlation work items."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Mapping

from nro.engine.bids import resolve_bids_table
from nro.engine.image_paths import image_source_paths
from nro.engine.paths import module_derivatives_root
from nro.engine.targets import is_surface_space
from nro.orchestration.contracts import WorkItemSpec
from nro.orchestration.planning_context import SubjectPlanningContext

from .contract import isc_output_paths, isc_target_location
from .definitions import scientific_definition, select_definitions

if TYPE_CHECKING:
    from nro.orchestration.catalog import ModuleDescriptor


def select_request_definitions(isc=(), isc_sets=None) -> dict[str, dict]:
    """Select the definitions a request plans, or raise ValueError when none match."""
    definitions = select_definitions(isc=tuple(isc), isc_sets=isc_sets)
    if not definitions:
        raise ValueError(
            "No isc definitions match the request; add one under isc/ in the "
            "definitions store, or select another with --isc or --isc-set"
        )
    return definitions


def run_events(run, markup=None):
    """Return the source events table that applies to ``run``, or None when none does."""

    try:
        return resolve_bids_table(run.path, suffix="events", markup=markup)
    except FileNotFoundError:
        return None


def plan_work_items(
    context: SubjectPlanningContext,
    upstream: Mapping[str, tuple[WorkItemSpec, ...]],
    descriptor: ModuleDescriptor,
) -> tuple[WorkItemSpec, ...]:
    """Construct one work item per selected definition and requested target pair.

    Each work item reads the cleaned runs of its definition's tasks. Their
    events tables are inputs too, so a changed events file makes the item
    stale. A participant with no runs of a definition's tasks gets no work item
    for it.
    """

    definitions = context.isc_definitions or {}
    module_root = module_derivatives_root(
        "isc",
        context.registered.directories[descriptor.configuration_class],
        project=context.project,
        bids_root=context.bids_root,
    )
    result = []
    for name, definition in definitions.items():
        scientific = scientific_definition(definition)
        tasks = set(scientific["tasks"])
        runs = tuple(run for run in context.runs if run.entities.get("task") in tasks)
        if not runs:
            continue
        events = tuple(
            dict.fromkeys(
                path for run in runs if (path := run_events(run, context.source_markup)) is not None
            )
        )
        sources = tuple(
            dict.fromkeys(
                path
                for run in runs
                for path in image_source_paths(run.path, markup=context.source_markup)
            )
        )
        for space, smoothing in context.target_pairs:
            clean = tuple(
                item.key
                for item in upstream["clean"]
                if item.entities.get("space") == space
                and item.entities.get("smoothing") == str(smoothing)
                and item.entities.get("task") in tasks
            )
            output_root, prefix = isc_target_location(
                module_root, context.sub_id, name, space, smoothing
            )
            domain = "surface" if is_surface_space(space) else "volume"
            paths = isc_output_paths(output_root, prefix, domain)
            result.append(
                context.target_work_item(
                    descriptor,
                    entities={"isc": name, "space": space, "smoothing": str(smoothing)},
                    space=space,
                    smoothing=smoothing,
                    dependencies=clean,
                    input_paths=(*sources, *events),
                    output_root=output_root,
                    output_prefix=prefix,
                    expected_outputs=(paths["manifest"], paths["index"]),
                    extra_arguments=(
                        "--isc",
                        name,
                        "--definition",
                        json.dumps(scientific, sort_keys=True),
                    ),
                    processing_values={"isc_definition": scientific},
                )
            )
    return tuple(result)
