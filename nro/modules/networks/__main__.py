"""Select inputs and run one individualized-networks module work item."""

import argparse
import logging
import time
from pathlib import Path

from nro.definitions.markup import load_source_markup
from nro.definitions.runtime import load_runtime_configuration
from nro.engine.bids import discover_raw_runs, matches_filter
from nro.engine.cli import module_target_parser, start_module_target, stderr
from nro.engine.io import flatten_paths, read_public_json, write_public_json
from nro.engine.paths import (
    anatomical_manifest_path,
    module_derivatives_root,
    module_output_roots,
    optional_path,
    work_item_work_dir,
)
from nro.engine.surface_geometry import anatomical_surface_paths
from nro.engine.targets import (
    is_surface_space,
    supported_output_spaces,
    target_output_names,
)
from nro.modules.dynconn.contract import dynconn_output_paths
from nro.modules.microparcellation.contract import microparcellation_output_paths
from nro.modules.networks.config import (
    ClusteringConfig,
    ConnectivityConfig,
    ConsensusConfig,
    FeatureReductionConfig,
    IcaConfig,
    InputsConfig,
    LabelingConfig,
    ModuleConfig,
    OslomConfig,
    OutputConfig,
)
from nro.modules.networks.module import build_module
from nro.modules.networks.paths import fixed_output_paths
from nro.modules.networks.references import reference_atlases
from nro.modules.networks.targets import (
    DynconnTarget,
    MicroparcellationTarget,
    discover_dynconn_targets,
    discover_microparcellation_targets,
)
from nro.orchestration.execution_context import ExecutionContext
from nro.orchestration.runner import Runner
from nro.orchestration.runner_graph import Step
from nro.orchestration.runtime import (
    load_runtime_workflow_snapshot,
    select_runtime_config,
    selected_configuration_fingerprint,
)
from nro.site.paths import bids_path


def _target_module_config(
    target: MicroparcellationTarget | DynconnTarget,
    output: Path,
    work: Path,
    prefix: str,
    config: dict,
    *,
    overwrite: bool | None,
    anatomical_manifest: Path | None,
    anatomical_reference: Path | None,
    mni_to_t1w_transform: Path | None,
    source_surfaces: tuple[Path, ...],
    labeling_surfaces: tuple[Path, ...] = (),
    wb_command: str | None = None,
) -> ModuleConfig:
    oslom = config["oslom"].copy()
    oslom["executable"] = optional_path(oslom.get("executable"))
    oslom["initial_partition"] = optional_path(oslom.get("initial_partition"))
    oslom["extra_args"] = tuple(oslom["extra_args"])
    return ModuleConfig(
        inputs=InputsConfig(
            source=config["connectivity_source"],
            source_manifest=target.manifest,
            features=(
                target.connectivity
                if isinstance(target, MicroparcellationTarget)
                else target.timeseries
            ),
            spatial_reference=(
                target.microparcels
                if isinstance(target, MicroparcellationTarget)
                else target.timeseries
            ),
            source_representation=(
                "microparcel_connectivity"
                if isinstance(target, MicroparcellationTarget)
                else target.representation
            ),
            domain=target.domain,
            space=target.space,
            smoothing_mm=target.smoothing_mm,
            source_surfaces=source_surfaces,
            anatomical_manifest=anatomical_manifest,
            anatomical_reference=anatomical_reference,
            mni_to_t1w_transform=mni_to_t1w_transform,
            labeling_surfaces=labeling_surfaces,
            wb_command=wb_command,
        ),
        output=OutputConfig(
            directory=output,
            work_directory=work,
            prefix=prefix,
            overwrite=config["overwrite"] if overwrite is None else overwrite,
        ),
        connectivity_source=str(config["connectivity_source"]),
        connectivity=ConnectivityConfig(**config["connectivity"]),
        parcellation_strategy=str(config["parcellation_strategy"]),
        feature_reduction=FeatureReductionConfig(**config["feature_reduction"]),
        ica=IcaConfig(**config["ica"]),
        clustering=ClusteringConfig(**config["clustering"]),
        oslom=OslomConfig(**oslom),
        consensus=ConsensusConfig(**config["consensus"]),
        labeling=LabelingConfig(**config["labeling"]),
    )


def _labeling_geometry(
    config: dict,
    space: str,
    anatomical_manifest: Path | None,
    participant: str,
) -> tuple[tuple[Path, ...], str | None]:
    """Return the native surfaces and Workbench that surface references need.

    Surface references reach native targets through the participant's white,
    pial, and registration-sphere surfaces. Nothing is needed when labeling is
    off or selects only volume references.
    """
    labeling = config["labeling"]
    if not labeling["enabled"] or not any(
        atlas.kind == "surface" for atlas in reference_atlases(labeling["references"])
    ):
        return (), None
    from nro.site.configuration import settings

    # The labeling step resolves the executable when it runs.
    wb_command = str(settings()[0]["workbench"])
    # validate_config rejects a native target that lacks these surfaces.
    if space not in {"T1w", "fsnative", "MNI152NLin2009cAsym"} or anatomical_manifest is None:
        return (), wb_command
    surfaces: list[Path] = []
    for kind in ("white", "pial", "sphere.reg"):
        surfaces.extend(
            anatomical_surface_paths(anatomical_manifest.parent, participant, kind, "fsnative")
        )
    return tuple(surfaces), wb_command


def make_target_config(
    project,
    participant,
    networks_id,
    config,
    *,
    overwrite=None,
    source_manifest=None,
    anatomical_reference=None,
    mni_to_t1w_transform=None,
    anatomical_manifest=None,
    execution_context: ExecutionContext | None = None,
):
    """Construct a networks config for one requested space and smoothing level."""
    subject_id = f"sub-{participant}"
    if execution_context is not None and execution_context.project != project:
        raise ValueError("Networks project differs from its execution context")
    if source_manifest is None:
        raise ValueError("source_manifest must be derived from the requested space and smoothing")
    source = str(config["connectivity_source"])
    targets = (
        discover_microparcellation_targets((source_manifest,))
        if source == "microparcellation"
        else discover_dynconn_targets((source_manifest,))
    )
    if len(targets) != 1:
        raise ValueError(f"Expected one {source} target, found {len(targets)}")
    target = targets[0]
    if target.domain == "surface":
        if isinstance(target, MicroparcellationTarget):
            source_surfaces = target.source_surfaces
        elif target.space == "fsnative":
            if anatomical_manifest is None:
                raise ValueError("Native dynconn networks require an anatomical manifest")
            source_surfaces = anatomical_surface_paths(
                anatomical_manifest.parent, participant, "midthickness", target.space
            )
        else:
            import nibabel as nib

            from nro.engine.templates import find_fsaverage_surface

            image = nib.load(str(target.timeseries))
            axis = image.header.get_axis(1)
            if not isinstance(axis, nib.cifti2.BrainModelAxis):
                raise ValueError(f"Expected dynconn CIFTI brain models: {target.timeseries}")
            structures = tuple(axis.iter_structures())
            if len(structures) != 2:
                raise ValueError("Surface dynconn must contain ordered left and right cortex")
            source_surfaces = tuple(
                find_fsaverage_surface(
                    hemi=hemi,
                    surface="midthickness",
                    n_vertices=len(structure_axis),
                )
                for hemi, (_, _, structure_axis) in zip(("L", "R"), structures)
            )
    else:
        source_surfaces = ()
    labeling_surfaces, wb_command = _labeling_geometry(
        config, target.space, anatomical_manifest, participant
    )
    output_base, work_base = module_output_roots(
        "networks", networks_id, project=project, execution_context=execution_context
    )
    target_dir, target_prefix = target_output_names(
        subject_id,
        target.space,
        target.smoothing_mm,
    )
    return (
        target,
        _target_module_config(
            target,
            output_base / subject_id,
            work_item_work_dir(
                "networks",
                work_base,
                sub_id=subject_id,
                space=target.space,
                smoothing_mm=target.smoothing_mm,
            ),
            target_prefix,
            config,
            overwrite=overwrite,
            anatomical_manifest=anatomical_manifest,
            anatomical_reference=anatomical_reference,
            mni_to_t1w_transform=mni_to_t1w_transform,
            source_surfaces=source_surfaces,
            labeling_surfaces=labeling_surfaces,
            wb_command=wb_command,
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the module entry-point parser used by orchestration workers and direct runs."""
    return module_target_parser("Estimate networks for one space and smoothing level.")


def main(argv: list[str] | None = None, *, execution_context: ExecutionContext | None = None):
    """Execute networks with one configured feature source and anatomy selection."""
    args = build_parser().parse_args(argv)
    participant = start_module_target(args, execution_context)
    bids_root = Path(bids_path() if execution_context is None else execution_context.paths.bids)
    smoothing_mm = args.smoothing
    runtime_config = select_runtime_config(
        project=args.project,
        workflow_id=args.workflow,
        configuration_class="networks",
        execution_context=execution_context,
    )
    networks_id, config = load_runtime_configuration(runtime_config, "networks")
    snapshot = load_runtime_workflow_snapshot(runtime_config)
    configurations = snapshot["configurations"]
    source_module = str(config["connectivity_source"])
    source_configuration = configurations[source_module]
    source_config = source_configuration.get("resolved") or {}
    participant_id = f"sub-{participant}"
    load_source_markup(
        config["markup"],
        args.project,
        bids_root / args.project / participant_id,
    )
    output_spaces = supported_output_spaces(
        str(configurations["anat"]["resolved"]["fsaverage_template"])
    )
    if args.space not in output_spaces:
        raise SystemExit(
            f"space-{args.space} is not published by func; choose from {', '.join(output_spaces)}"
        )
    anat_id = str(configurations["anat"]["directory"])
    anat_manifest_path = anatomical_manifest_path(
        participant_id,
        project=args.project,
        anat_id=anat_id,
        bids_root=bids_root,
    )
    if execution_context is not None:
        anat_manifest_path = execution_context.input_path(anat_manifest_path)
    if not anat_manifest_path.is_file():
        raise FileNotFoundError(f"Missing anatomical publication manifest: {anat_manifest_path}")
    anat_manifest = read_public_json(anat_manifest_path)
    anat_outputs = anat_manifest.get("outputs") or {}
    anatomical_reference_value = anat_outputs.get("brain_image")
    mni_to_t1w_value = (anat_outputs.get("xfms") or {}).get("mni_to_t1w")
    if not anatomical_reference_value or not mni_to_t1w_value:
        raise ValueError(
            f"Anatomical manifest lacks outputs.brain_image or outputs.xfms.mni_to_t1w: "
            f"{anat_manifest_path}"
        )
    anatomical_reference = Path(str(anatomical_reference_value))
    mni_to_t1w_transform = Path(str(mni_to_t1w_value))
    missing_anatomical_inputs = [
        str(path) for path in (anatomical_reference, mni_to_t1w_transform) if not path.is_file()
    ]
    if missing_anatomical_inputs:
        raise FileNotFoundError(
            "Anatomical manifest records missing labeling input(s): "
            + ", ".join(missing_anatomical_inputs)
        )
    source_runs = tuple(
        run
        for run in discover_raw_runs(bids_root / args.project / participant_id)
        if matches_filter(run.entities, source_config.get("input_filter"))
    )
    source_base = module_derivatives_root(
        source_module,
        config["source_directory"],
        project=args.project,
        bids_root=bids_root,
    )
    _source_target, source_target_prefix = target_output_names(
        participant_id, args.space, smoothing_mm
    )
    source_subject = source_base / participant_id
    if source_module == "microparcellation":
        source_paths = microparcellation_output_paths(source_subject, source_target_prefix)
    else:
        domain = "surface" if is_surface_space(args.space) else "volume"
        source_paths = dynconn_output_paths(source_subject, source_target_prefix, domain)
    source_manifest = source_paths["manifest"]
    publication_index = source_paths["index"]
    if execution_context is not None:
        source_manifest = execution_context.input_path(source_manifest)
        publication_index = execution_context.input_path(publication_index)
    if not publication_index.is_file():
        raise FileNotFoundError(f"Missing {source_module} publication index: {publication_index}")
    index = read_public_json(publication_index)
    if (
        index.get("space") != args.space
        or index.get("smoothing_fwhm_mm") != smoothing_mm
        or str(Path(str(index.get("target_manifest", ""))).resolve())
        != str(source_manifest.resolve())
    ):
        raise ValueError(
            f"{source_module} publication manifest does not match the requested "
            f"space-{args.space} smoothing-{smoothing_mm}mm target: {publication_index}"
        )
    target, cfg = make_target_config(
        args.project,
        participant,
        networks_id,
        config,
        overwrite=True if args.overwrite else None,
        source_manifest=source_manifest,
        anatomical_manifest=anat_manifest_path,
        anatomical_reference=anatomical_reference,
        mni_to_t1w_transform=mni_to_t1w_transform,
        execution_context=execution_context,
    )
    stderr(
        f"Planned {source_module}-backed networks for {target.domain} space-{target.space} "
        f"smoothing-{target.smoothing_mm}mm\n"
    )
    runner = Runner(
        module_name="Subject Networks Module",
        container=None,
        binds=(),
        logger=logging.getLogger("networks"),
        execution_context=execution_context,
    )
    result = build_module(cfg, runner, completion_boundary=False)
    manifest = Path(result["manifest"])
    output_index = fixed_output_paths(cfg.output.directory, cfg.output.prefix)["index"]
    published_outputs = tuple(path for value in result.values() for path in flatten_paths(value))

    def published_paths(value: object):
        if isinstance(value, str):
            yield value
        elif isinstance(value, dict):
            for item in value.values():
                yield from published_paths(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                yield from published_paths(item)

    def index_payload() -> dict[str, object]:
        import yaml

        from nro.engine.references import resolve_public_payload

        publication = resolve_public_payload(
            manifest, yaml.safe_load(manifest.read_text(encoding="utf-8")) or {}
        )
        public_outputs = [
            path
            for value in (publication.get("outputs") or {}).values()
            for path in published_paths(value)
        ]
        return {
            "manifest_version": 1,
            "module": "networks",
            "participant": participant_id,
            "domain": target.domain,
            "space": target.space,
            "smoothing_fwhm_mm": target.smoothing_mm,
            "source_runs": [source.stem for source in source_runs],
            "target_manifest": str(manifest),
            "public_outputs": [*public_outputs, str(manifest)],
            "configuration_fingerprint": selected_configuration_fingerprint(),
            "complete": True,
        }

    def validate_index() -> tuple[bool, str]:
        try:
            current = read_public_json(output_index)
        except (OSError, ValueError, TypeError):
            return False, "Networks publication index is missing or unreadable."
        if current != index_payload():
            return False, "Networks publication index differs from the requested module."
        return True, "Networks publication index is complete and current."

    runner.add_step(
        Step.python(
            name="Write Networks Publication Index",
            outputs=(output_index,),
            inputs=published_outputs,
            force=bool(args.overwrite),
            action=lambda: write_public_json(output_index, index_payload()),
            validate=validate_index,
            completion_boundary=True,
        )
    )
    started = time.perf_counter()
    stderr(
        f"Running networks for {target.domain} space-{target.space} "
        f"smoothing-{target.smoothing_mm}mm\n"
    )
    runner.execute_graph(started_at=started)
    for name, path in result.items():
        print(
            f"{target.domain}/space-{target.space}/smoothing-{target.smoothing_mm}mm/{name}: {path}"
        )


if __name__ == "__main__":
    main()
