"""Planner-facing construction of intersubject-correlation work items."""

from __future__ import annotations

from typing import TYPE_CHECKING, Mapping

from nro.engine.bids import resolve_bids_table
from nro.engine.paths import module_derivatives_root
from nro.engine.targets import is_surface_space, smoothing_entity_value
from nro.orchestration.contracts import WorkItemSpec
from nro.orchestration.planning_context import SubjectPlanningContext

from .contract import isc_output_paths

if TYPE_CHECKING:
    from nro.orchestration.catalog import ModuleDescriptor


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
    """Construct one participant work item for each requested target pair.

    The work item reads the cleaned runs of the configured tasks. Their events
    tables are inputs too, so a changed events file makes the item stale.
    """

    directory_label = context.registered.directories[descriptor.configuration_class]
    output_base = module_derivatives_root(
        "isc",
        directory_label,
        project=context.project,
        bids_root=context.bids_root,
    )
    events = tuple(
        dict.fromkeys(
            path
            for run in context.runs
            if (path := run_events(run, context.source_markup)) is not None
        )
    )
    output_root = output_base / context.sub_id
    result = []
    for space, smoothing in context.target_pairs:
        entities = {"space": space, "smoothing": str(smoothing)}
        prefix = f"{context.sub_id}_space-{space}_smoothing-{smoothing_entity_value(smoothing)}"
        clean = tuple(
            item.key
            for item in upstream["clean"]
            if item.entities.get("space") == space
            and item.entities.get("smoothing") == str(smoothing)
        )
        domain = "surface" if is_surface_space(space) else "volume"
        paths = isc_output_paths(output_root, prefix, domain)
        result.append(
            context.target_work_item(
                descriptor,
                entities=entities,
                space=space,
                smoothing=smoothing,
                dependencies=clean,
                input_paths=(*context.aggregate_source_inputs, *events),
                output_root=output_root,
                output_prefix=prefix,
                expected_outputs=(paths["manifest"], paths["index"]),
            )
        )
    return tuple(result)
