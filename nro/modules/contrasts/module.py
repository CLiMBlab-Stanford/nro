"""Construct a complete contrasts runner from an analysis model and source runs."""

import json
import logging
from copy import deepcopy
from functools import partial
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import yaml
from scipy.ndimage import gaussian_filter

from nro.definitions.schema import scientific_values
from nro.engine.bids import BidsRun, bids_dataset_root, resolve_bids_table
from nro.engine.container import ContainerSettings, build_container
from nro.engine.image_paths import sidecar_json_path
from nro.engine.io import (
    atomic_output_path,
    atomic_write_json,
    atomic_write_text,
    read_public_json,
    write_public_json,
)
from nro.engine.paths import module_artifact_root, work_item_work_dir
from nro.engine.references import portable_public_payload
from nro.engine.stimuli import annotation_inputs, expand_presentations
from nro.engine.targets import is_surface_space
from nro.engine.templates import find_fsaverage_surface
from nro.orchestration.execution_context import ExecutionContext
from nro.orchestration.runner import Runner
from nro.orchestration.runner_graph import Step

from . import work_layout
from .compiler import compile_model, realize_run_node
from .contract import (
    contrasts_output_contract,
    definition_fingerprint,
    estimation_fingerprint,
    response_scaling_metadata,
    validate_completion,
)
from .design import build_design
from .estimation import evaluate_maps, meta_records, run_records
from .io import read_timeseries, save_fit, write_statmaps
from .models import validate_run_groups
from .paths import artifact_root, completion_path, node_prefix, work_item_prefix
from .report import write_design
from .statistics import RunFit, UnidentifiableDesignError, fit_glm, percent_signal_change
from .task_models import scientific_model

LOG = logging.getLogger(__name__)

_DENOISING_POLICY_FIELDS = ("applied", "method", "mode")


def _input_denoising(run: str, metadata: dict) -> dict:
    """Separate the shared denoising policy from one run's observed outcome."""
    if not isinstance(metadata, dict):
        raise ValueError("Functional denoising metadata must be an object")
    return {
        "policy": {field: metadata.get(field) for field in _DENOISING_POLICY_FIELDS},
        "runs": {run: metadata},
    }


def _merge_input_denoising(documents: list[dict]) -> dict:
    """Merge per-run denoising provenance while requiring a common policy."""
    if not documents:
        raise ValueError("Contrasts aggregation requires at least one input")
    policy = documents[0]["input_denoising"]["policy"]
    runs = {}
    for document in documents:
        value = document["input_denoising"]
        if value["policy"] != policy:
            raise ValueError("Functional denoising policies differ within one contrasts target")
        for run, metadata in value["runs"].items():
            if run in runs and json.dumps(runs[run], sort_keys=True) != json.dumps(
                metadata, sort_keys=True
            ):
                raise ValueError(f"Functional denoising metadata conflict for {run}")
            runs[run] = metadata
    return {"policy": policy, "runs": runs}


def functional_paths(
    project_root: Path,
    func_id: str,
    run: BidsRun,
    space: str,
) -> tuple[Path, ...]:
    """Select the canonical functional outputs from the upstream workflow."""
    relative = run.path.parent.relative_to(project_root)
    directory = module_artifact_root(project_root, "func", func_id) / relative
    if is_surface_space(space):
        return tuple(
            directory / f"{run.stem}_space-{space}_hemi-{h}_desc-preproc_bold.func.gii"
            for h in ("L", "R")
        )
    return (directory / f"{run.stem}_space-{space}_desc-preproc_bold.nii.gz",)


def _write_manifest(
    path: Path, base: dict, *, outputs: list[Path], records: list, omissions: list, sources: dict
) -> None:
    previous = read_public_json(path) if path.is_file() else {}
    value = {
        **base,
        "complete": True,
        "public_outputs": sorted(set(str(p) for p in outputs)),
        "records": records,
        "omissions": omissions,
        "source_fits": sources,
        "output_metadata_contract": contrasts_output_contract(),
    }
    write_public_json(path, value)
    # Only superseded files explicitly owned by this node's prior inventory may
    # disappear when an effect becomes unavailable. Never scan/delete by suffix.
    subject_root = next(
        parent
        for parent in path.parents
        if parent.name == f"sub-{str(base['participant']).removeprefix('sub-')}"
    )
    for old in set(previous.get("public_outputs", [])) - set(value["public_outputs"]):
        candidate = Path(old)
        if candidate.is_relative_to(subject_root) and candidate.name.startswith(
            base["prefix"] + "_"
        ):
            candidate.unlink(missing_ok=True)


def _publish_records(
    records: list, sources: dict, prefix: Path, geometry: dict, base: dict, config: dict
) -> list[Path]:
    grouped: dict[Path, list[dict]] = {}
    for record in records:
        if record.get("internal"):
            continue
        entities = {
            {"session": "ses", "direction": "dir", "acquisition": "acq"}.get(k, k): v
            for k, v in record["entities"].items()
        }
        extra = "".join(
            f"_{key}-{value}"
            for key, value in entities.items()
            if key not in {"subject", "task"}
            and value is not None
            and f"_{key}-{value}" not in prefix.name
        )
        destination = prefix.with_name(f"{prefix.name}{extra}")
        if base["node"] == "session" and (session := entities.get("ses")):
            task_directory = prefix.parent.parent
            destination = (
                task_directory.parent
                / f"ses-{session}"
                / task_directory.name
                / prefix.parent.name
                / destination.name
            )
        grouped.setdefault(destination, []).append(record)

    outputs = []
    for destination, selected_records in grouped.items():
        evaluated = []
        for record in selected_records:
            maps = evaluate_maps(record["recipe"], sources, block_size=config["spatial_block_size"])
            if record["test"] == "pass":
                maps = {key: maps[key] for key in ("effect", "variance", "dof")}
            evaluated.append((record, maps))
        metadata = {
            "Model": base["model"],
            "Node": base["node"],
            "Space": base["space"],
            "SmoothingFWHMmm": base["smoothing"],
            "DegreesOfFreedomMethod": "conditional-GLS; independent-run Satterthwaite",
            "NoiseModel": config["noise_model"],
            "AggregationWeighting": base["aggregation_weighting"],
            **response_scaling_metadata(),
            "InvalidLocations": "NaN t/DOF where variance is zero",
            "InputDenoising": base["input_denoising"],
            "InferenceLimitations": "Conditional on estimated AR groups and, if selected, precision weights; approximate t reference",
        }
        outputs.extend(write_statmaps(destination, evaluated, geometry, metadata))
    return outputs


def create_fit_step(
    *,
    run: BidsRun,
    images: tuple[Path, ...],
    original_images: tuple[Path, ...],
    confounds_path: Path,
    events_path: Path,
    node: dict,
    prefix: Path,
    base: dict,
    config: dict,
    annotation_paths: tuple[Path, ...] = (),
) -> Step:
    """Declare one independent run fit, with runtime omissions recorded in its manifest.

    When the model names an annotation, presentation rows are expanded from
    ``annotation_paths`` before the StartTime adjustment, and the expanded
    table is saved beside the design.
    """
    annotation = node["Model"]["Software"]["nro"].get("annotation")
    manifest = prefix.with_name(prefix.name + "_manifest.json")

    def reusable_fit(inputs: tuple[Path, ...]) -> tuple[dict, dict, dict] | None:
        """Return a prior compact fit when only its contrast program changed."""
        if config["overwrite"] or not manifest.is_file():
            return None
        try:
            previous = read_public_json(manifest)
            if previous["definition_fingerprint"] == base["definition_fingerprint"]:
                return None
            if estimation_fingerprint(
                previous["model_document"], previous["configuration"]
            ) != estimation_fingerprint(base["model_document"], config):
                return None
            if manifest.stat().st_mtime_ns < max(path.stat().st_mtime_ns for path in inputs):
                return None
            sources = previous["source_fits"]
            if set(sources) != {run.stem}:
                return None
            arrays = sources[run.stem]["arrays"]
            if any(
                not Path(path).is_file() or not Path(path).stat().st_size
                for path in arrays.values()
            ):
                return None
            return previous, sources, previous["geometry"]
        except (OSError, ValueError, TypeError, KeyError):
            return None

    def action() -> None:
        confounds = pd.read_csv(confounds_path, sep="\t")
        events = pd.read_csv(events_path, sep="\t")
        metadata = read_public_json(sidecar_json_path(original_images[0]))
        fit_base = {
            **base,
            "input_denoising": _input_denoising(run.stem, metadata["Denoising"]),
        }
        tr = float(metadata["RepetitionTime"])
        expanded_outputs = []
        if annotation:
            events, annotation_sources = expand_presentations(
                events,
                annotation=annotation,
                dataset_root=bids_dataset_root(run.path),
                source=events_path,
            )
            fit_base["annotation"] = {"label": annotation, "stimuli": annotation_sources}
            expanded_path = prefix.with_name(prefix.name + f"_annot-{annotation}_events.tsv")
            atomic_write_text(expanded_path, events.to_csv(sep="\t", index=False))
            expanded_outputs.append(expanded_path)
        events["onset"] -= float(metadata.get("StartTime", 0))
        compiled_path = prefix.with_name(prefix.name + "_statsmodel.json")
        compiled = deepcopy(base["model_document"])
        resolved_node = realize_run_node(node, events, confounds, config)
        compiled["Nodes"][0] = resolved_node
        atomic_write_json(compiled_path, compiled)
        try:
            design = build_design(resolved_node, events, confounds, tr, config)
        except UnidentifiableDesignError as error:
            LOG.warning("Omitting %s: %s", run.stem, error)
            _write_manifest(
                manifest,
                fit_base,
                outputs=[compiled_path, *expanded_outputs],
                records=[],
                sources={},
                omissions=[
                    {
                        "run": run.stem,
                        "contrast": None,
                        "reason": "unidentifiable_temporal_model",
                        "detail": str(error),
                    }
                ],
            )
            return
        if annotation:
            design.metadata["PredictorSources"] = {
                name: f"events.tsv+annot-{annotation}" if origin == "events.tsv" else origin
                for name, origin in design.metadata["PredictorSources"].items()
            }
        design_outputs = [compiled_path, *expanded_outputs, *write_design(prefix, design)]
        entities = {"subject": base["participant"]}
        entities.update(
            {
                {"ses": "session", "dir": "direction", "acq": "acquisition"}.get(k, k): v
                for k, v in run.entities.items()
                if k != "sub"
            }
        )
        key = run.stem
        records, omissions = run_records(node, design.names, design, key, entities)
        if not records:
            _write_manifest(
                manifest,
                {**fit_base, "design_metadata": design.metadata},
                outputs=design_outputs,
                records=[],
                omissions=omissions,
                sources={},
            )
            return
        fit_inputs = (
            *images,
            confounds_path,
            events_path,
            *annotation_paths,
            sidecar_json_path(original_images[0]),
        )
        reusable = reusable_fit(fit_inputs)
        if reusable is not None:
            previous = reusable[0]
            prior_metadata = previous.get("design_metadata", {})
            prior_estimability = np.asarray(
                prior_metadata.get("CoefficientEstimability", []), dtype=float
            )
            if (
                prior_metadata.get("Predictors") != design.names
                or prior_estimability.shape != design.estimability.shape
                or not np.allclose(prior_estimability, design.estimability)
            ):
                reusable = None
        if reusable is None:
            data, geometry = read_timeseries(images)
            if len(data) != len(confounds):
                raise ValueError("Functional frame count differs from confounds")
            data, invalid_locations = percent_signal_change(data, design.retained)
            design.metadata["ResponseScalingInvalidLocations"] = invalid_locations
            grid = (
                np.array([0.0]) if config["noise_model"] == "ols" else np.asarray(config["ar_grid"])
            )
            LOG.info(
                "Fitting %s: %d retained frames, %d observation dimensions, %d predictors, %d locations",
                run.stem,
                design.retained.sum(),
                design.matrix.shape[0],
                design.matrix.shape[1],
                data.shape[1],
            )
            fitted = fit_glm(
                data,
                design.matrix,
                retained=design.retained,
                ar_grid=grid,
                block_size=config["spatial_block_size"],
            )
            mapping = design.coefficient_map
            fit = RunFit(
                (mapping @ fitted.beta).astype(np.float32),
                fitted.residual_variance,
                fitted.groups,
                np.array([mapping @ covariance @ mapping.T for covariance in fitted.covariance]),
                fitted.dof,
                fitted.ar_coefficients,
            )
            fit_record, outputs = save_fit(prefix, fit)
            sources = {key: fit_record}
        else:
            previous, sources, geometry = reusable
            prior_metadata = previous.get("design_metadata", {})
            if "ResponseScalingInvalidLocations" in prior_metadata:
                design.metadata["ResponseScalingInvalidLocations"] = prior_metadata[
                    "ResponseScalingInvalidLocations"
                ]
            outputs = [Path(path) for path in sources[key]["arrays"].values()]
            LOG.info("Reusing the compact GLM fit for %s; updating contrasts only", run.stem)
            if geometry["domain"] == "volume":
                geometry = {**geometry, "reference": nib.load(geometry["reference_path"])}
        outputs.extend(design_outputs)
        outputs.extend(_publish_records(records, sources, prefix, geometry, fit_base, config))
        spatial = {key: value for key, value in geometry.items() if key != "reference"}
        if geometry["domain"] == "volume":
            spatial["affine"] = geometry["reference"].affine.tolist()
            spatial["reference_path"] = str(original_images[0])
        _write_manifest(
            manifest,
            {**fit_base, "design_metadata": design.metadata, "geometry": spatial},
            outputs=outputs,
            records=records,
            omissions=omissions,
            sources=sources,
        )

    return Step.python(
        name=f"Fit {run.stem}",
        outputs=(manifest,),
        inputs=(
            *images,
            confounds_path,
            events_path,
            *annotation_paths,
            sidecar_json_path(original_images[0]),
        ),
        action=action,
        validate=partial(
            validate_completion,
            manifest,
            definition={
                "model": base["model_document"],
                "config": scientific_values("contrasts", config),
            },
        ),
        force=bool(config["overwrite"]),
    )


def create_meta_step(
    *, inputs: tuple[Path, ...], edge: dict, node: dict, prefix: Path, base: dict, config: dict
) -> Step:
    """Declare a session or subject summary without refitting time series."""
    manifest = prefix.with_name(prefix.name + "_manifest.json")

    def action() -> None:
        parents = [read_public_json(path) for path in inputs]
        input_denoising = _merge_input_denoising(parents)
        meta_base = {**base, "input_denoising": input_denoising}
        records, omissions = meta_records(
            node,
            [r for p in parents for r in p["records"]],
            edge,
            weighting=node["Model"]["Software"]["nro"]["aggregation_weighting"],
        )
        sources = {key: value for p in parents for key, value in p["source_fits"].items()}
        spatial = [p["geometry"] for p in parents if p["records"]]
        geometry = spatial[0] if spatial else None
        for candidate in spatial[1:]:
            if any(
                candidate.get(key) != geometry.get(key) for key in ("domain", "shape", "counts")
            ):
                raise ValueError("Run geometries differ within one contrasts target")
            if geometry["domain"] == "volume" and not np.allclose(
                candidate["affine"], geometry["affine"]
            ):
                raise ValueError("Run affines differ; pooled voxel correspondence is undefined")
        if geometry and geometry["domain"] == "volume":
            geometry = {**geometry, "reference": nib.load(geometry["reference_path"])}
        outputs = (
            _publish_records(records, sources, prefix, geometry, meta_base, config)
            if records
            else []
        )
        _write_manifest(
            manifest,
            {**meta_base, "geometry": spatial[0] if spatial else None},
            outputs=outputs,
            records=records,
            omissions=omissions,
            sources=sources,
        )

    return Step.python(
        name=f"Aggregate {node['Name']}",
        inputs=inputs,
        outputs=(manifest,),
        action=action,
        validate=partial(
            validate_completion,
            manifest,
            definition={
                "model": base["model_document"],
                "config": scientific_values("contrasts", config),
                "runs": base["runs"],
            },
        ),
        force=bool(config["overwrite"]),
    )


def create_smoothing_step(
    source: Path,
    output: Path,
    *,
    smoothing: int,
    surface: Path | None,
    wb_command: str,
    run_command,
    overwrite: bool,
) -> Step:
    """Declare Euclidean volume or Workbench geodesic surface smoothing."""

    def action() -> None:
        with atomic_output_path(output) as staged:
            if surface is not None:
                run_command(
                    [
                        wb_command,
                        "-metric-smoothing",
                        str(surface),
                        str(source),
                        str(smoothing),
                        str(staged),
                        "-fwhm",
                    ]
                )
            else:
                image = nib.load(str(source))
                axes = image.affine[:3, :3]
                spacing = np.linalg.norm(axes, axis=0)
                if not np.allclose((axes / spacing).T @ (axes / spacing), np.eye(3), atol=1e-4):
                    raise ValueError("Euclidean smoothing requires an orthogonal voxel grid")
                sigma = smoothing / np.sqrt(8 * np.log(2)) / spacing
                values = gaussian_filter(
                    np.asarray(image.dataobj, dtype=np.float32), (*sigma, 0), mode="constant"
                )
                nib.save(nib.Nifti1Image(values, image.affine, image.header), staged)

    return Step.python(
        name=f"Smooth {source.name}",
        inputs=(source, *((surface,) if surface else ())),
        outputs=(output,),
        action=action,
        force=overwrite,
    )


def build_module(
    *,
    runs: tuple[BidsRun, ...],
    participant: str,
    project_root: Path,
    func_id: str,
    config_id: str,
    model_id: str,
    model: dict,
    config: dict,
    space: str,
    smoothing: int,
    work_root: Path,
    anat_id: str,
    output_root: Path | None = None,
    execution_context: ExecutionContext | None = None,
) -> tuple[Runner, Path]:
    """Construct one participant/model/space/smoothing DAG.

    The returned runner owns the complete graph but has not assessed or
    executed it. The second value is the completion artifact produced by its
    terminal step.
    """
    if not runs or smoothing < 0 or config["noise_model"] not in {"ols", "ar1"}:
        raise ValueError(
            "Contrasts requires selected runs, nonnegative smoothing and ols/ar1 noise"
        )
    if config["spatial_block_size"] < 1:
        raise ValueError("Invalid block-size configuration")
    task_definition = scientific_model(model)
    model = compile_model(
        task_definition, model_id, config, sessions=any("ses" in run.entities for run in runs)
    )
    validate_run_groups(runs, model["Nodes"][0], participant)
    root = output_root or artifact_root(project_root, config_id, participant)
    if execution_context is not None:
        if project_root != execution_context.paths.source_project(execution_context.project):
            raise ValueError("Contrasts project differs from its execution context")
        root = execution_context.output_path(root)
        work_root = execution_context.output_path(work_root, private=True)
    prefix = work_item_prefix(participant, model_id, space, smoothing)
    work_directory = work_item_work_dir(
        "contrasts", work_root, sub_id=f"sub-{participant}", prefix=prefix
    )
    container = None
    if smoothing and is_surface_space(space):
        container = build_container(
            ContainerSettings.from_config(config["container"]),
            work_directory=work_directory,
            execution_context=execution_context,
        )
    runner = Runner(
        module_name="contrasts",
        container=container,
        binds=(),
        logger=LOG,
        execution_context=execution_context,
    )
    step_directory = runner.declare_work_root(work_directory, move=work_layout.move)
    scientific_config = scientific_values("contrasts", config)
    definition = {"model": model, "config": scientific_config}
    base = {
        "model": model_id,
        "participant": participant,
        "space": space,
        "smoothing": smoothing,
        "configuration": scientific_config,
        "model_document": model,
        "task_model": task_definition,
        "prefix": prefix,
        "aggregation_weighting": config["aggregation_weighting"],
        "definition_fingerprint": definition_fingerprint(definition),
    }
    manifests = {}
    root_node = model["Nodes"][0]
    for run in runs:
        original = functional_paths(
            project_root,
            func_id,
            run,
            space,
        )
        if execution_context is not None:
            original = tuple(execution_context.input_path(path) for path in original)
        images = original
        if smoothing:
            smoothed = []
            for index, source in enumerate(original):
                surface = None
                if source.name.endswith(".gii"):
                    if space == "fsnative":
                        anatomy = (
                            module_artifact_root(project_root, "anat", anat_id)
                            / f"sub-{participant}"
                            / "anat"
                        )
                        anatomy_manifest = (
                            anatomy / f"sub-{participant}_desc-preprocessAnat_manifest.json"
                        )
                        if execution_context is not None:
                            anatomy_manifest = execution_context.input_path(anatomy_manifest)
                        surfaces = read_public_json(anatomy_manifest)["outputs"]["surfaces"]
                        surface = Path(surfaces[f"{'lh' if index == 0 else 'rh'}.midthickness"])
                    else:
                        count_vertices = len(nib.load(str(source)).darrays[0].data)
                        surface = find_fsaverage_surface(
                            hemi="L" if index == 0 else "R",
                            surface="midthickness",
                            n_vertices=count_vertices,
                        )
                output = step_directory(work_layout.smoothing_key(source.name)) / source.name
                runner.add_step(
                    create_smoothing_step(
                        source,
                        output,
                        smoothing=smoothing,
                        surface=surface,
                        wb_command=Path(config["wb_command"]).name,
                        run_command=runner.run_child,
                        overwrite=bool(config["overwrite"]),
                    )
                )
                smoothed.append(output)
            images = tuple(smoothed)
        destination = node_prefix(
            root,
            prefix,
            root_node,
            run_stem=run.stem,
            pooled_tasks=isinstance(model["Input"]["task"], list),
        )
        confounds = original[0].parent / f"{run.stem}_desc-confounds_timeseries.tsv"
        events = resolve_bids_table(run.path, suffix="events")
        annotation = root_node["Model"]["Software"]["nro"].get("annotation")
        step = create_fit_step(
            run=run,
            images=images,
            original_images=original,
            confounds_path=confounds,
            events_path=events,
            node=root_node,
            prefix=destination,
            base={**base, "node": root_node["Name"]},
            config=config,
            annotation_paths=(
                annotation_inputs(events, run.path, annotation) if annotation else ()
            ),
        )
        runner.add_step(
            step.with_parameters(
                {
                    "model": model,
                    "configuration": scientific_values("contrasts", config),
                }
            )
        )
        manifests.setdefault(root_node["Name"], []).extend(step.outputs)
    definition = {**definition, "runs": [run.stem for run in runs]}
    base = {
        **base,
        "runs": definition["runs"],
        "definition_fingerprint": definition_fingerprint(definition),
    }
    for node in model["Nodes"][1:]:
        edge = next(e for e in model["Edges"] if e["Destination"] == node["Name"])
        step = create_meta_step(
            inputs=tuple(manifests[edge["Source"]]),
            edge=edge,
            node=node,
            prefix=node_prefix(root, prefix, node),
            base={**base, "node": node["Name"]},
            config=config,
        )
        runner.add_step(step)
        manifests[node["Name"]] = list(step.outputs)
    completion = completion_path(root, prefix)
    inputs = tuple(path for paths in manifests.values() for path in paths)

    def finalize() -> None:
        documents = [read_public_json(path) for path in inputs]
        input_denoising = _merge_input_denoising(documents)
        outputs = list(inputs) + [
            Path(p) for document in documents for p in document["public_outputs"]
        ]
        source_path = completion.with_name(prefix + "_model.yml")
        config_path = completion.with_name(prefix + "_configuration.json")
        compiled_path = completion.with_name(prefix + "_statsmodel.json")
        atomic_write_text(
            source_path,
            yaml.safe_dump(portable_public_payload(source_path, task_definition), sort_keys=False),
        )
        write_public_json(config_path, config)
        write_public_json(compiled_path, model)
        outputs.extend((source_path, config_path, compiled_path))
        _write_manifest(
            completion,
            {**base, "node": "module", "input_denoising": input_denoising},
            outputs=outputs,
            records=[r for d in documents for r in d["records"]],
            omissions=[o for d in documents for o in d["omissions"]],
            sources={k: v for d in documents for k, v in d["source_fits"].items()},
        )

    runner.add_step(
        Step.python(
            name="Publish contrasts",
            inputs=inputs,
            outputs=(completion,),
            action=finalize,
            validate=partial(validate_completion, completion, definition=definition),
            completion_boundary=True,
            force=bool(config["overwrite"]),
        )
    )
    return runner, completion


def run_module(
    *,
    runs: tuple[BidsRun, ...],
    participant: str,
    project_root: Path,
    func_id: str,
    config_id: str,
    model_id: str,
    model: dict,
    config: dict,
    space: str,
    smoothing: int,
    work_root: Path,
    anat_id: str,
    output_root: Path | None = None,
    execution_context: ExecutionContext | None = None,
) -> Path:
    """Construct and execute one participant/model/space/smoothing DAG.

    Return the completion artifact after the shared runner has executed or
    skipped every declared step.
    """
    runner, completion = build_module(
        runs=runs,
        participant=participant,
        project_root=project_root,
        func_id=func_id,
        anat_id=anat_id,
        config_id=config_id,
        model_id=model_id,
        model=model,
        config=config,
        space=space,
        smoothing=smoothing,
        work_root=work_root,
        output_root=output_root,
        execution_context=execution_context,
    )
    runner.execute_graph()
    return completion
