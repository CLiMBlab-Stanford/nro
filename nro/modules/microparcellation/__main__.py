"""Select inputs and run one microparcellation module work item."""

import argparse
import logging
import time
from pathlib import Path

from nro.definitions.markup import load_source_markup
from nro.definitions.runtime import load_runtime_configuration
from nro.engine.bids import (
    discover_raw_runs,
    matches_filter,
)
from nro.engine.clean_targets import CleanTarget, expected_clean_target
from nro.engine.cli import module_target_parser, start_module_target, stderr
from nro.engine.gray_matter import infer_gray_matter_mask
from nro.engine.io import flatten_paths, read_public_json, write_public_json
from nro.engine.paths import (
    anatomical_manifest_path,
    module_output_roots,
    work_item_work_dir,
)
from nro.engine.surface_geometry import surface_geometry
from nro.engine.targets import (
    supported_output_spaces,
    target_output_names,
)
from nro.modules.microparcellation.config import (
    CoarseningConfig,
    ConnectivityConfig,
    InputsConfig,
    ModuleConfig,
    OutputConfig,
    QualityConfig,
)
from nro.modules.microparcellation.contract import microparcellation_output_paths
from nro.modules.microparcellation.module import build_module
from nro.orchestration.execution_context import ExecutionContext
from nro.orchestration.runner import Runner
from nro.orchestration.runner_graph import Step
from nro.orchestration.runtime import (
    load_runtime_workflow_snapshot,
    select_runtime_config,
    selected_configuration_fingerprint,
)
from nro.site.paths import bids_path


def make_target_config(
    project,
    participant,
    microparcellation_id,
    config,
    *,
    overwrite=None,
    clean_target: CleanTarget | None = None,
    execution_context: ExecutionContext | None = None,
):
    """Construct a module config for one requested space and smoothing level."""
    sub_id = f"sub-{participant}"
    if execution_context is not None and execution_context.project != project:
        raise ValueError("Microparcellation project differs from its execution context")
    if clean_target is None:
        raise ValueError("clean_target must be constructed from source BIDS and requested entities")
    target = clean_target
    output_base, work_base = module_output_roots(
        "microparcellation",
        microparcellation_id,
        project=project,
        execution_context=execution_context,
    )
    if target.domain == "surface":
        manifest_path = anatomical_manifest_path(
            sub_id,
            project=project,
            anat_id=config["anat_directory"],
            bids_root=None if execution_context is None else execution_context.paths.bids,
        )
        if execution_context is not None and target.space == "fsnative":
            manifest_path = execution_context.input_path(manifest_path)
        anat_path = manifest_path.parent
        surfaces = surface_geometry(
            anat_path,
            participant,
            config["surface"],
            target.space,
            target.functional[0],
        )
        mask = None
    else:
        surfaces = ()
        mask = infer_gray_matter_mask(
            target.functional,
            config["mask"],
            project=project,
            participant=participant,
            anat_directory=config["anat_directory"],
            space=target.space,
            execution_context=execution_context,
        )
    target_name, target_prefix = target_output_names(sub_id, target.space, target.smoothing_mm)
    cfg = ModuleConfig(
        inputs=InputsConfig(
            functional=target.functional,
            temporal_masks=target.temporal_masks,
            domain=target.domain,
            space=target.space,
            smoothing_mm=target.smoothing_mm,
            surface=surfaces,
            mask=mask,
            mask_threshold=float(config["mask_threshold"]),
            volume_connectivity=int(config["volume_connectivity"]),
        ),
        output=OutputConfig(
            directory=output_base / sub_id,
            work_directory=work_item_work_dir(
                "microparcellation",
                work_base,
                sub_id=sub_id,
                space=target.space,
                smoothing_mm=target.smoothing_mm,
            ),
            prefix=target_prefix,
            overwrite=config["overwrite"] if overwrite is None else overwrite,
        ),
        coarsening=CoarseningConfig(**config["coarsening"]),
        connectivity=ConnectivityConfig(**config["connectivity"]),
        quality=QualityConfig(**config["quality"]),
    )
    return target, cfg


def build_parser() -> argparse.ArgumentParser:
    """Build the module entry-point parser used by orchestration workers and direct runs."""
    return module_target_parser(
        "Compute surface or gray-matter volume microparcels and dense connectivity."
    )


def main(argv: list[str] | None = None, *, execution_context: ExecutionContext | None = None):
    """Resolve selected inputs and execute microparcellation in its owner's tree."""
    args = build_parser().parse_args(argv)
    participant = start_module_target(args, execution_context)
    smoothing_mm = args.smoothing
    runtime_config = select_runtime_config(
        project=args.project,
        workflow_id=args.workflow,
        configuration_class="microparcellation",
        execution_context=execution_context,
    )
    microparcellation_id, config = load_runtime_configuration(runtime_config, "microparcellation")
    snapshot = load_runtime_workflow_snapshot(runtime_config)
    participant_id = f"sub-{participant}"
    source_subject = (
        Path(bids_path() if execution_context is None else execution_context.paths.bids)
        / args.project
        / participant_id
    )
    load_source_markup(config["markup"], args.project, source_subject)
    source_runs = discover_raw_runs(source_subject)
    selected_runs = tuple(
        run for run in source_runs if matches_filter(run.entities, config["input_filter"])
    )
    output_spaces = supported_output_spaces(
        str(snapshot["configurations"]["anat"]["resolved"]["fsaverage_template"])
    )
    if args.space not in output_spaces:
        raise SystemExit(
            f"space-{args.space} is not published by func; choose from {', '.join(output_spaces)}"
        )
    clean_target = expected_clean_target(
        selected_runs,
        space=args.space,
        smoothing_mm=smoothing_mm,
        project=args.project,
        clean_id=str(snapshot["configurations"]["clean"]["directory"]),
        execution_context=execution_context,
    )
    target, cfg = make_target_config(
        args.project,
        participant,
        microparcellation_id,
        config,
        overwrite=True if args.overwrite else None,
        clean_target=clean_target,
        execution_context=execution_context,
    )
    stderr(
        f"Planned {target.domain} space-{target.space} "
        f"smoothing-{target.smoothing_mm}mm "
        "microparcellation target\n"
    )
    runner = Runner(
        module_name="Subject Microparcellation Module",
        container=None,
        binds=(),
        logger=logging.getLogger("microparcellation"),
        execution_context=execution_context,
    )
    result = build_module(cfg, runner, completion_boundary=False)
    manifest = Path(result["manifest"])
    publication_index = microparcellation_output_paths(cfg.output.directory, cfg.output.prefix)[
        "index"
    ]
    published_outputs = tuple(path for value in result.values() for path in flatten_paths(value))
    payload = {
        "manifest_version": 1,
        "module": "microparcellation",
        "participant": participant_id,
        "domain": target.domain,
        "space": target.space,
        "smoothing_fwhm_mm": target.smoothing_mm,
        "source_runs": [source.stem for source in selected_runs],
        "target_manifest": str(manifest),
        "public_outputs": [str(path) for path in published_outputs],
        "configuration_fingerprint": selected_configuration_fingerprint(),
        "complete": True,
    }

    def validate_index() -> tuple[bool, str]:
        try:
            current = read_public_json(publication_index)
        except (OSError, ValueError, TypeError):
            return False, "Microparcellation publication index is missing or unreadable."
        if current != payload:
            return False, "Microparcellation publication index differs from the requested module."
        return True, "Microparcellation publication index is complete and current."

    runner.add_step(
        Step.python(
            name="Write Microparcellation Publication Index",
            outputs=(publication_index,),
            inputs=published_outputs,
            force=bool(args.overwrite),
            action=lambda: write_public_json(publication_index, payload),
            validate=validate_index,
            completion_boundary=True,
        )
    )
    started = time.perf_counter()
    stderr(
        f"Running {target.domain} space-{target.space} "
        f"smoothing-{target.smoothing_mm}mm "
        f"microparcellation using {len(target.functional)} functional run(s)\n"
    )
    runner.execute_graph(started_at=started)
    for name, path in result.items():
        print(
            f"{target.domain}/space-{target.space}/smoothing-{target.smoothing_mm}mm/{name}: {path}"
        )


if __name__ == "__main__":
    main()
