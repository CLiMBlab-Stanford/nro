"""Planner-facing construction of temporal signal-to-noise work items."""

from __future__ import annotations

from typing import TYPE_CHECKING, Mapping

from nro.engine.paths import module_derivatives_root
from nro.modules.tsnr.contract import tsnr_output_paths, work_item_prefix
from nro.orchestration.contracts import WorkItemSpec
from nro.orchestration.planning_context import SubjectPlanningContext

if TYPE_CHECKING:
    from nro.orchestration.catalog import ModuleDescriptor


def plan_work_items(
    context: SubjectPlanningContext,
    upstream: Mapping[str, tuple[WorkItemSpec, ...]],
    descriptor: ModuleDescriptor,
) -> tuple[WorkItemSpec, ...]:
    """Construct one participant work item per target over every selected run."""
    func = {work_item.output_prefix: work_item for work_item in upstream["func"]}
    anat = upstream["anat"][0]
    directory_label = context.registered.directories[descriptor.configuration_class]
    output_root = (
        module_derivatives_root(
            "tsnr", directory_label, project=context.project, bids_root=context.bids_root
        )
        / context.sub_id
    )
    dependencies = (*(func[run.stem].key for run in context.runs), anat.key)
    result = []
    for space, smoothing in context.target_pairs:
        prefix = work_item_prefix(context.participant, space, smoothing)
        result.append(
            context.target_work_item(
                descriptor,
                entities={"space": space, "smoothing": str(smoothing)},
                space=space,
                smoothing=smoothing,
                dependencies=dependencies,
                input_paths=context.aggregate_source_inputs,
                output_root=output_root,
                output_prefix=prefix,
                expected_outputs=tuple(
                    tsnr_output_paths(output_root, prefix, space)[name]
                    for name in ("manifest", "index")
                ),
            )
        )
    return tuple(result)
