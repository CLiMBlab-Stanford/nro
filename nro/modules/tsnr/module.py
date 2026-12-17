"""Construct the runner graph of one temporal signal-to-noise work item.

One work item covers a participant, space, and smoothing level. Its graph has
a node for each selected run, which maps that run's tSNR, and a subject node,
which averages the run maps. A final step publishes the manifest and the
publication index.
"""

from __future__ import annotations

import logging
from functools import partial
from pathlib import Path

import numpy as np
import yaml

from nro.definitions.schema import scientific_values
from nro.engine.bids import BidsRun
from nro.engine.container import ContainerSettings, build_container
from nro.engine.io import atomic_write_text, read_public_json, write_public_json
from nro.engine.paths import module_artifact_root, work_item_work_dir
from nro.engine.references import portable_public_payload
from nro.engine.smoothing import create_smoothing_step
from nro.engine.targets import is_surface_space
from nro.engine.templates import find_fsaverage_surface
from nro.orchestration.execution_context import ExecutionContext
from nro.orchestration.runner import Runner
from nro.orchestration.runner_graph import Step

from .compute import load_map, load_run, summarize, temporal_mask, tsnr_map, write_maps
from .contract import (
    HEMISPHERES,
    run_label,
    run_output_paths,
    tsnr_output_contract,
    tsnr_output_paths,
    validate_tsnr_manifest,
    work_item_prefix,
)

LOG = logging.getLogger(__name__)


def functional_paths(
    project_root: Path, func_id: str, run: BidsRun, space: str
) -> tuple[Path, ...]:
    """Return the preprocessed BOLD files that func publishes for one run and space."""
    relative = run.path.parent.relative_to(project_root)
    directory = module_artifact_root(project_root, "func", func_id) / relative
    if is_surface_space(space):
        return tuple(
            directory / f"{run.stem}_space-{space}_hemi-{hemi}_desc-preproc_bold.func.gii"
            for hemi in HEMISPHERES
        )
    return (directory / f"{run.stem}_space-{space}_desc-preproc_bold.nii.gz",)


def _map_outputs(paths: dict[str, Path], space: str) -> tuple[Path, ...]:
    if is_surface_space(space):
        return tuple(paths[f"tsnr_{hemi}"] for hemi in HEMISPHERES)
    return (paths["tsnr"],)


def _smoothing_surface(source: Path, index: int, *, space: str, anatomy_manifest: Path) -> Path:
    if space == "fsnative":
        surfaces = read_public_json(anatomy_manifest)["outputs"]["surfaces"]
        return Path(surfaces[f"{'lh' if index == 0 else 'rh'}.midthickness"])
    import nibabel as nib

    return find_fsaverage_surface(
        hemi=HEMISPHERES[index],
        surface="midthickness",
        n_vertices=len(nib.load(str(source)).darrays[0].data),
    )


def create_run_step(
    *,
    run: BidsRun,
    images: tuple[Path, ...],
    confounds: Path,
    outputs: dict[str, Path],
    space: str,
    settings: dict,
    overwrite: bool,
) -> Step:
    """Declare the run node: estimate one run's tSNR map and summary."""
    maps = _map_outputs(outputs, space)
    pattern = settings["temporal_mask_regex"]

    def action() -> None:
        data = load_run(images)
        retained, columns = temporal_mask(
            confounds if pattern is not None else None, pattern, data.shape[0]
        )
        kept = int(retained.sum())
        minimum = max(int(settings["minimum_retained_frames"]), int(settings["detrend_order"]) + 2)
        defined = kept >= minimum
        values = (
            tsnr_map(data, retained, int(settings["detrend_order"]))
            if defined
            else np.zeros(data.shape[1], dtype=np.float32)
        )
        write_maps(values, images, maps)
        write_public_json(
            outputs["summary"],
            {
                "run": run.stem,
                "defined": defined,
                "reason": None if defined else f"{kept} retained frames; at least {minimum} needed",
                "frames": int(data.shape[0]),
                "retained_frames": kept,
                "temporal_mask_columns": columns,
                "detrend_order": int(settings["detrend_order"]),
                **summarize(values),
            },
        )

    return Step.python(
        name=f"Map Run tSNR {run_label(run.stem)}",
        inputs=(*images, *((confounds,) if pattern is not None else ())),
        outputs=(*maps, outputs["summary"]),
        action=action,
        parameters={"run": run.stem, "settings": settings},
        force=overwrite,
    )


def create_subject_step(
    *,
    run_outputs: list[dict[str, Path]],
    outputs: dict[str, Path],
    space: str,
    overwrite: bool,
) -> Step:
    """Declare the subject node: average the defined run maps location by location."""
    maps = _map_outputs(outputs, space)
    inputs = tuple(path for paths in run_outputs for path in paths.values())

    def action() -> None:
        stack = [
            load_map(_map_outputs(paths, space))
            for paths in run_outputs
            if read_public_json(paths["summary"])["defined"]
        ]
        templates = _map_outputs(run_outputs[0], space)
        if stack:
            values = np.stack(stack)
            counts = (values > 0).sum(axis=0)
            total = np.where(values > 0, values, 0).sum(axis=0)
            average = np.divide(total, counts, out=np.zeros_like(total), where=counts > 0)
        else:
            average = np.zeros_like(load_map(templates))
        write_maps(average.astype(np.float32), templates, maps)

    return Step.python(
        name="Average Subject tSNR",
        inputs=inputs,
        outputs=maps,
        action=action,
        parameters={"aggregation": "mean of defined runs"},
        force=overwrite,
    )


def build_module(
    *,
    runs: tuple[BidsRun, ...],
    participant: str,
    project_root: Path,
    func_id: str,
    anat_id: str,
    config_id: str,
    config: dict,
    space: str,
    smoothing: int,
    work_root: Path,
    output_root: Path | None = None,
    execution_context: ExecutionContext | None = None,
) -> tuple[Runner, dict[str, Path]]:
    """Construct one participant/space/smoothing tSNR graph without executing it.

    Return the runner and the subject-level public paths, including the
    manifest and publication index written by the terminal step.
    """
    if not runs:
        raise ValueError("tSNR requires at least one selected run")
    if smoothing < 0:
        raise ValueError("tSNR smoothing must be nonnegative")
    participant = participant.removeprefix("sub-")
    sub_id = f"sub-{participant}"
    root = output_root or module_artifact_root(project_root, "tsnr", config_id) / sub_id
    if execution_context is not None:
        if project_root != execution_context.paths.source_project(execution_context.project):
            raise ValueError("tSNR project differs from its execution context")
        root = execution_context.output_path(root)
        work_root = execution_context.output_path(work_root, private=True)
    prefix = work_item_prefix(participant, space, smoothing)
    work_directory = work_item_work_dir("tsnr", work_root, sub_id=sub_id, prefix=prefix)
    container = None
    if smoothing and is_surface_space(space):
        container = build_container(
            ContainerSettings.from_config(config["container"]),
            work_directory=work_directory,
            execution_context=execution_context,
        )
    runner = Runner(
        module_name="tsnr",
        container=container,
        binds=(),
        logger=LOG,
        execution_context=execution_context,
    )
    step_directory = runner.declare_work_root(work_directory)
    overwrite = bool(config["overwrite"])
    settings = {
        key: config[key]
        for key in ("temporal_mask_regex", "detrend_order", "minimum_retained_frames")
    }
    anatomy_manifest = (
        module_artifact_root(project_root, "anat", anat_id)
        / sub_id
        / "anat"
        / f"{sub_id}_desc-preprocessAnat_manifest.json"
    )
    if execution_context is not None:
        anatomy_manifest = execution_context.input_path(anatomy_manifest)

    run_outputs: list[dict[str, Path]] = []
    for run in runs:
        original = functional_paths(project_root, func_id, run, space)
        if execution_context is not None:
            original = tuple(execution_context.input_path(path) for path in original)
        images = original
        if smoothing:
            smoothed = []
            for index, source in enumerate(original):
                surface = (
                    _smoothing_surface(
                        source,
                        index,
                        space=space,
                        anatomy_manifest=anatomy_manifest,
                    )
                    if source.name.endswith(".gii")
                    else None
                )
                output = step_directory("smooth-" + source.name.split(".", 1)[0]) / source.name
                runner.add_step(
                    create_smoothing_step(
                        source,
                        output,
                        smoothing=smoothing,
                        surface=surface,
                        wb_command=Path(config["wb_command"]).name,
                        run_command=runner.run_child,
                        overwrite=overwrite,
                    )
                )
                smoothed.append(output)
            images = tuple(smoothed)
        paths = run_output_paths(root, prefix, run.stem, space)
        runner.add_step(
            create_run_step(
                run=run,
                images=images,
                confounds=original[0].parent / f"{run.stem}_desc-confounds_timeseries.tsv",
                outputs=paths,
                space=space,
                settings=settings,
                overwrite=overwrite,
            )
        )
        run_outputs.append(paths)

    subject = tsnr_output_paths(root, prefix, space)
    subject_maps = _map_outputs(subject, space)
    runner.add_step(
        create_subject_step(
            run_outputs=run_outputs, outputs=subject, space=space, overwrite=overwrite
        )
    )

    domain = "surface" if is_surface_space(space) else "volume"
    published = (
        *subject_maps,
        *(path for paths in run_outputs for path in paths.values()),
    )
    scientific = scientific_values("tsnr", config)

    def manifest_document() -> dict:
        summaries = {
            paths["summary"].name: read_public_json(paths["summary"]) for paths in run_outputs
        }
        return {
            "manifest_version": 1,
            "module": "tsnr",
            "participant": sub_id,
            "domain": domain,
            "space": space,
            "smoothing_fwhm_mm": smoothing,
            "runs": [run.stem for run in runs],
            "run_summaries": {value["run"]: value for value in summaries.values()},
            "subject": {
                "aggregation": "mean of defined runs",
                "defined_runs": sum(1 for value in summaries.values() if value["defined"]),
                **summarize(load_map(subject_maps)),
            },
            "outputs": [str(path) for path in published],
            "config": scientific,
            "output_metadata_contract": tsnr_output_contract(),
        }

    def index_document() -> dict:
        return {
            "manifest_version": 1,
            "module": "tsnr",
            "participant": sub_id,
            "space": space,
            "smoothing_fwhm_mm": smoothing,
            "source_runs": [run.stem for run in runs],
            "target_manifest": str(subject["manifest"]),
            "public_outputs": [str(path) for path in (*published, subject["manifest"])],
            "complete": True,
        }

    def publish() -> None:
        document = manifest_document()
        validate_tsnr_manifest(document)
        atomic_write_text(
            subject["manifest"],
            yaml.safe_dump(portable_public_payload(subject["manifest"], document), sort_keys=False),
        )
        write_public_json(subject["index"], index_document())

    runner.add_step(
        Step.python(
            name="Publish tSNR",
            inputs=published,
            outputs=(subject["manifest"], subject["index"]),
            action=publish,
            validate=partial(_validate_publication, subject["index"], index_document),
            parameters={"config": scientific, "runs": [run.stem for run in runs]},
            completion_boundary=True,
            force=overwrite,
        )
    )
    return runner, subject


def _validate_publication(index: Path, expected) -> tuple[bool, str]:
    try:
        current = read_public_json(index) == expected()
    except (OSError, TypeError, ValueError):
        current = False
    return current, (
        "tSNR publication index is current."
        if current
        else "tSNR publication index is missing or outdated."
    )


def run_module(**arguments) -> dict[str, Path]:
    """Construct and execute one tSNR graph; return its subject-level public paths."""
    runner, subject = build_module(**arguments)
    runner.execute_graph()
    return subject
