"""Plan participant fROI work items on top of contrasts and networks work items."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import TYPE_CHECKING, Mapping

from nro.engine.parcels import parcel_identity
from nro.engine.paths import anatomical_manifest_path, module_derivatives_root
from nro.orchestration.contracts import WorkItemSpec

from .contract import froi_label, subject_output_paths, subject_prefix
from .definitions import scientific_definition, select_definitions, sources

if TYPE_CHECKING:
    from nro.orchestration.catalog import ModuleDescriptor
    from nro.orchestration.planning_context import SubjectPlanningContext


def referenced_models(definitions: Mapping[str, dict]) -> tuple[str, ...]:
    """Return the `contrasts` model IDs that the definitions read, in first-use order."""
    return tuple(
        dict.fromkeys(
            source.model
            for definition in definitions.values()
            for source in sources(definition)
            if source.module == "contrasts"
        )
    )


def select_froi_definitions(*, froi=(), froi_sets=None) -> dict[str, dict]:
    """Select definitions by ANALYSIS/VARIANT ID or set; set ``main`` by default."""
    analyses = tuple(identifier.split("/")[0] for identifier in froi)
    return select_definitions(analyses=analyses, variants=tuple(froi), froi_sets=froi_sets)


def participant_rows(project_root: Path) -> dict[str, dict[str, str]]:
    """Read ``participants.tsv`` keyed by participant label without ``sub-``."""
    path = Path(project_root) / "participants.tsv"
    if not path.is_file():
        return {}
    with path.open(newline="") as stream:
        return {
            str(row.get("participant_id", "")).removeprefix("sub-"): row
            for row in csv.DictReader(stream, delimiter="\t")
        }


def includes_participant(subjects: dict, participant: str, rows: Mapping[str, dict]) -> bool:
    """Return whether a definition's ``subjects`` selector admits a participant.

    ``match`` compares ``participants.tsv`` values as text. A participant
    missing from the table, or with a missing column, does not match.
    """
    participant = participant.removeprefix("sub-")
    include = subjects.get("include", "all")
    if include != "all" and participant not in include:
        return False
    if participant in subjects.get("exclude", ()):
        return False
    row = rows.get(participant)
    for column, accepted in subjects.get("match", {}).items():
        if row is None or str(row.get(column, "")) not in accepted:
            return False
    return True


def _contrast_item(upstream, model: str, space: str, smoothing: int) -> WorkItemSpec | None:
    task, variant = model.split("/")
    for item in upstream.get("contrasts", ()):
        entities = item.entities
        if (
            entities.get("task") == task
            and entities.get("model") == variant
            and entities.get("space") == space
            and entities.get("smoothing") == str(smoothing)
        ):
            return item
    return None


def _network_item(upstream, space: str, smoothing: int) -> WorkItemSpec | None:
    for item in upstream.get("networks", ()):
        if item.entities == {"space": space, "smoothing": str(smoothing)}:
            return item
    return None


def plan_work_items(
    context: SubjectPlanningContext,
    upstream: Mapping[str, tuple[WorkItemSpec, ...]],
    descriptor: ModuleDescriptor,
) -> tuple[WorkItemSpec, ...]:
    """Plan one work item per selected definition, space, and smoothing value.

    A participant is skipped for a definition when its ``subjects`` selector
    excludes them or when an upstream contrast or network work item it reads
    was not planned, for example because the participant has no runs of a
    model's task.
    """
    definitions = context.froi_definitions or {}
    if not definitions:
        return ()
    rows = participant_rows(context.project_root)
    anat = upstream["anat"][0]
    anatomy_manifest = anatomical_manifest_path(
        context.sub_id,
        project=context.project,
        anat_id=context.registered.directories["anat"],
        bids_root=context.bids_root,
    )
    base = module_derivatives_root(
        "froi",
        context.registered.directories[descriptor.configuration_class],
        project=context.project,
        bids_root=context.bids_root,
    )
    result = []
    for identifier, definition in definitions.items():
        if not includes_participant(definition["subjects"], context.participant, rows):
            continue
        scientific = scientific_definition(definition)
        for space, smoothing in context.target_pairs:
            items = []
            for source in sources(definition):
                item = (
                    _contrast_item(upstream, source.model, space, smoothing)
                    if source.module == "contrasts"
                    else _network_item(upstream, space, smoothing)
                )
                if item is None:
                    break
                items.append(item)
            else:
                items = list({item.key: item for item in items}.values())
                root = base / context.sub_id / f"froi-{froi_label(identifier)}"
                prefix = subject_prefix(context.participant, identifier, space, smoothing)
                outputs = subject_output_paths(root, prefix)
                result.append(
                    context.target_work_item(
                        descriptor,
                        entities={
                            "froi": identifier,
                            "space": space,
                            "smoothing": str(smoothing),
                        },
                        space=space,
                        smoothing=smoothing,
                        dependencies=(*(item.key for item in items), anat.key),
                        input_paths=(
                            *(item.expected_outputs[0] for item in items),
                            anatomy_manifest,
                        ),
                        output_root=root,
                        output_prefix=prefix,
                        expected_outputs=(outputs["manifest"], outputs["values"]),
                        extra_arguments=(
                            "--froi",
                            identifier,
                            "--definition",
                            json.dumps(scientific, sort_keys=True),
                        ),
                        processing_values={
                            "froi_definition": scientific,
                            **(
                                {"parcel_set": parcel_identity(scientific["parcels"])}
                                if scientific["parcels"]
                                else {}
                            ),
                        },
                    )
                )
    return tuple(result)


def plan_dataset_items(
    *,
    project: str,
    subject_items: tuple[WorkItemSpec, ...],
    descriptor: ModuleDescriptor,
    workflow,
    registered,
    registry,
    bids_root: Path,
    memory_gb: int,
    max_memory_gb: int,
) -> tuple[WorkItemSpec, ...]:
    """Plan one project-scope ``node-dataset`` item per definition, space, and smoothing.

    Each item depends on the subject fROI items with the same entities. The
    sorted participant list enters the processing contract, so planning a
    participant who was not included before makes the group item stale.
    """
    import sys

    from nro.orchestration.contracts import PROJECT_SCOPE
    from nro.orchestration.planning_context import work_item_key

    from .contract import dataset_output_paths, dataset_prefix

    groups: dict[tuple[str, str, str], list[WorkItemSpec]] = {}
    for item in subject_items:
        if item.module == descriptor.name and not item.is_project_scope:
            entities = item.entities
            groups.setdefault(
                (entities["froi"], entities["space"], entities["smoothing"]), []
            ).append(item)
    configuration_class = descriptor.configuration_class
    base = module_derivatives_root(
        "froi",
        registered.directories[configuration_class],
        project=project,
        bids_root=bids_root,
    )
    result = []
    for (identifier, space, smoothing), items in sorted(groups.items()):
        items = sorted(items, key=lambda item: item.participant)
        definition = items[0].work_item_contract["processing"]["froi_definition"]
        entities = {"froi": identifier, "node": "dataset", "space": space, "smoothing": smoothing}
        root = base / f"froi-{froi_label(identifier)}" / "node-dataset"
        prefix = dataset_prefix(identifier, space, int(smoothing))
        outputs = dataset_output_paths(root, prefix)
        participants = [item.participant for item in items]
        result.append(
            WorkItemSpec.create(
                key=work_item_key(
                    project,
                    descriptor.name,
                    registered.lineage_fingerprints[configuration_class],
                    "",
                    entities,
                ),
                module=descriptor.name,
                project=project,
                participant="",
                entities=entities,
                scope=PROJECT_SCOPE,
                module_lineage_id=registered.lineages[configuration_class],
                config_fingerprint=workflow.configuration(
                    configuration_class
                ).scientific_fingerprint,
                directory_label=registered.directories[configuration_class],
                runtime_config=registry.runtime_config_path(registered, configuration_class),
                command=(
                    sys.executable,
                    "-m",
                    descriptor.execution_module,
                    "--project",
                    project,
                    "--dataset",
                    "--space",
                    space,
                    "--smoothing",
                    smoothing,
                    "--froi",
                    identifier,
                    "--definition",
                    json.dumps(definition, sort_keys=True),
                    "--participants",
                    *participants,
                ),
                dependencies=tuple(item.key for item in items),
                input_paths=tuple(
                    subject_output_paths(item.output_root, item.output_prefix)["values"]
                    for item in items
                ),
                output_root=root,
                output_prefix=prefix,
                output_format=descriptor.output_format,
                resource_class=descriptor.resource_class,
                memory_gb=memory_gb,
                max_memory_gb=max_memory_gb,
                expected_outputs=(outputs["manifest"], outputs["statistics"], outputs["values"]),
                processing={
                    **descriptor.processing_contract(),
                    "froi_definition": definition,
                    "participants": participants,
                },
            )
        )
    return tuple(result)
