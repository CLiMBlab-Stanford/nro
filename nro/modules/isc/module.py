"""Construct the subject graph of the intersubject-correlation module.

The graph mirrors low-rank dynconn. It admits cleaned runs, fits one low-rank
factorization jointly over them, and publishes the spatial factor ``P``, one
temporal-factor table per included run, and a manifest. ``Q P^T``
approximates each run's standardized retained data, so a viewer can correlate
a seed in one participant with every location in another from the factors
alone.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

from nro.definitions.schema import scientific_values
from nro.engine.cleaned_timeseries import (
    CleanedRunInclusionPolicy,
    cleaned_run_exclusions,
    load_cleaned_run_metadata,
    load_retained_frame_mask,
    standardized_retained_frames,
)
from nro.engine.connectivity import connectivity_run_weights
from nro.engine.execution import create_configuration_snapshot_step
from nro.engine.image_paths import sidecar_json_path
from nro.engine.images import surface_timeseries_shape
from nro.engine.io import atomic_write_json, atomic_write_text
from nro.engine.low_rank import fit_low_rank_correlation, write_pseudo_timeseries
from nro.engine.references import portable_public_payload, resolve_public_payload
from nro.orchestration.runner import Runner, write_completion_breadcrumb
from nro.orchestration.runner_graph import Step
from nro.orchestration.runtime import selected_configuration_fingerprint

from .config import ModuleConfig, scientific_parameters, validate_config
from .contract import (
    TEMPORAL_FACTOR_DESCRIPTION,
    component_columns,
    isc_output_contract,
    isc_output_paths,
    temporal_factor_paths,
    validate_isc_manifest,
)
from .events import events_identity

TEMPORAL_BLOCK_FRAMES = 32
STANDARDIZATION = (
    "retained frames centered and scaled to unit sum of squares per location within each run"
)


def _repetition_time(sidecar: Path) -> float:
    document = json.loads(sidecar.read_text(encoding="utf-8"))
    value = document.get("RepetitionTime")
    if value is None or float(value) <= 0:
        raise ValueError(f"Cleaned sidecar lacks a positive RepetitionTime: {sidecar}")
    return float(value)


def _weighted_blocks(
    cfg: ModuleConfig,
    included: list[dict[str, object]],
    *,
    spatial_shape: tuple[int, ...],
    reference_affine: np.ndarray | None,
):
    for record in included:
        data = standardized_retained_frames(
            cfg.inputs.functional[int(record["run_index"])],
            domain=cfg.inputs.domain,
            spatial_shape=spatial_shape,
            reference_affine=reference_affine,
        )
        data *= np.sqrt(np.float32(record["normalized_weight"]))
        for start in range(0, len(data), TEMPORAL_BLOCK_FRAMES):
            yield data[start : start + TEMPORAL_BLOCK_FRAMES]


def _format(value: float) -> str:
    return repr(float(value))


def _temporal_table(retained: np.ndarray, factor: np.ndarray) -> str:
    """Return one run's temporal factor as TSV text with ``n/a`` on censored rows."""

    columns = component_columns(factor.shape[1])
    lines = ["\t".join(("retained", *columns))]
    rows = iter(factor)
    for keep in retained:
        if keep:
            lines.append("\t".join(("1", *(_format(value) for value in next(rows)))))
        else:
            lines.append("\t".join(("0", *("n/a" for _ in columns))))
    return "\n".join(lines) + "\n"


def _temporal_sidecar(
    cfg: ModuleConfig, record: dict[str, object], components: int
) -> dict[str, object]:
    """Return the JSON sidecar that describes one run's temporal-factor table."""

    columns = {
        "retained": {
            "Description": "1 when the cleaned run retained this volume, 0 when it was censored",
            "Levels": {"0": "censored", "1": "retained"},
        }
    }
    for name in component_columns(components):
        columns[name] = {
            "Description": (
                "Temporal factor Q in the Helmert coordinates of the spatial factor; "
                "n/a on censored volumes"
            )
        }
    return {
        **columns,
        "Description": (
            "Rows of the jointly fitted temporal factor Q for this run, one per acquired "
            "volume. Q times the transposed spatial factor approximates the run's "
            "standardized retained data before run weighting."
        ),
        "RunStem": record["stem"],
        "RunEntities": dict(record["entities"]),
        "RepetitionTime": record["repetition_time_seconds"],
        "NormalizedWeight": record["normalized_weight"],
        "EventsFingerprint": record["events_fingerprint"],
        "EventsOffsetSeconds": record["events_offset_seconds"],
        "StimulusColumns": list(cfg.stimulus_columns),
        "TimingResolutionSeconds": cfg.timing_resolution_seconds,
        "Standardization": STANDARDIZATION,
    }


def participant_steps(
    cfg: ModuleConfig,
    step_directory,
    *,
    completion_boundary: bool = True,
) -> tuple[tuple[Step, ...], dict[str, Path]]:
    """Return the subject graph's steps and its fixed public outputs.

    ``step_directory`` maps a step key to that step's work directory, as
    `Runner.declare_work_root` returns it.
    """

    validate_config(cfg)
    out = cfg.output.directory
    force = bool(cfg.output.overwrite)
    paths = isc_output_paths(out, cfg.output.prefix, cfg.inputs.domain)
    functional_inputs = tuple(path for group in cfg.inputs.functional for path in group)
    functional_sidecars = tuple(
        dict.fromkeys(sidecar_json_path(path) for path in functional_inputs)
    )
    events_inputs = tuple(dict.fromkeys(path for path in cfg.inputs.events if path is not None))
    source_inputs = (
        *functional_inputs,
        *functional_sidecars,
        *cfg.inputs.temporal_masks,
        *events_inputs,
    )
    steps: list[Step] = []

    initialized = step_directory("initialize") / "initialized.complete"

    def initialize() -> None:
        out.mkdir(parents=True, exist_ok=True)
        write_completion_breadcrumb(initialized, "isc output initialized\n")

    steps.append(
        Step.python(name="Initialize isc Outputs", outputs=(initialized,), action=initialize)
    )

    config_snapshot = step_directory("configuration") / "module-config.json"
    parameters = scientific_parameters(cfg)
    config_payload = scientific_values(
        "isc",
        {
            "inputs": asdict(cfg.inputs),
            **parameters,
            "output_prefix": cfg.output.prefix,
        },
    )
    steps.append(
        create_configuration_snapshot_step(
            config_snapshot,
            config_payload,
            name="Resolve isc Configuration",
            label="isc configuration",
            inputs=(initialized,),
            force=force,
        )
    )

    policy = CleanedRunInclusionPolicy(
        minimum_retained_frames=cfg.inclusion.minimum_retained_frames,
        minimum_retained_fraction=cfg.inclusion.minimum_retained_fraction,
        minimum_residual_design_dof=cfg.inclusion.minimum_residual_design_dof,
        minimum_participation_effective_rank=cfg.inclusion.minimum_participation_effective_rank,
        maximum_dominant_temporal_variance_fraction=(
            cfg.inclusion.maximum_dominant_temporal_variance_fraction
        ),
    )
    eligibility_path = step_directory("run-eligibility") / "run-eligibility.json"

    def eligibility_payload() -> dict[str, object]:
        included, skipped, included_metadata = [], [], []
        for index, (run, expected_mask) in enumerate(
            zip(cfg.inputs.functional, cfg.inputs.temporal_masks)
        ):
            metadata = load_cleaned_run_metadata(run)
            if metadata.temporal_mask_file.resolve() != expected_mask.resolve():
                raise ValueError(
                    "Cleaned sidecar names an unexpected temporal mask: "
                    f"{metadata.temporal_mask_file} != {expected_mask}"
                )
            events = cfg.inputs.events[index]
            identity = (
                None
                if events is None
                else events_identity(
                    events,
                    stimulus_columns=cfg.stimulus_columns,
                    timing_resolution_seconds=cfg.timing_resolution_seconds,
                )
            )
            reasons = cleaned_run_exclusions(metadata, policy)
            record = {
                "run_index": index,
                "stem": cfg.inputs.run_stems[index],
                "entities": dict(cfg.inputs.run_entities[index]),
                "files": [str(path) for path in run],
                "sidecars": [str(path) for path in metadata.sidecars],
                "temporal_mask": str(metadata.temporal_mask_file),
                "total_frames": metadata.total_frames,
                "retained_frames": metadata.retained_frames,
                "algebraic_temporal_rank": metadata.algebraic_temporal_rank,
                "repetition_time_seconds": _repetition_time(metadata.sidecars[0]),
                "events": None if events is None else str(events),
                "events_fingerprint": None if identity is None else identity.fingerprint,
                "events_offset_seconds": None if identity is None else identity.offset_seconds,
            }
            if reasons:
                skipped.append({**record, "reasons": list(reasons)})
            else:
                included.append(record)
                included_metadata.append(metadata)
        retained = sum(int(record["retained_frames"]) for record in included)
        if len(included) < cfg.inclusion.minimum_usable_runs:
            raise ValueError(
                f"Only {len(included)} cleaned runs are usable; at least "
                f"{cfg.inclusion.minimum_usable_runs} are required"
            )
        if retained < cfg.inclusion.minimum_aggregate_retained_frames:
            raise ValueError(
                f"Usable runs contain {retained} retained frames; at least "
                f"{cfg.inclusion.minimum_aggregate_retained_frames} are required"
            )
        weights = connectivity_run_weights(included_metadata, weighting=cfg.weighting)
        start = 0
        for record, weight in zip(included, weights):
            record["effective_dof"] = weight.effective_dof
            record["normalized_weight"] = weight.normalized_weight
            record["start_frame"] = start
            start += int(record["retained_frames"])
            record["stop_frame"] = start
        return {"included": included, "skipped": skipped, "concatenated_frames": retained}

    def assess_runs() -> None:
        atomic_write_json(eligibility_path, eligibility_payload())

    def validate_eligibility() -> tuple[bool, str]:
        try:
            cached = json.loads(eligibility_path.read_text(encoding="utf-8"))
            current = eligibility_payload()
        except (OSError, TypeError, ValueError) as error:
            return False, f"Run eligibility is unreadable or invalid: {error}"
        if cached != current:
            return False, "Run eligibility no longer matches cleaned-run metadata or events."
        return True, "Run eligibility matches cleaned-run metadata and events."

    steps.append(
        Step.python(
            name="Assess Cleaned Runs and Events",
            inputs=source_inputs,
            outputs=(eligibility_path,),
            force=force,
            action=assess_runs,
            validate=validate_eligibility,
            parameters={
                "inclusion": parameters["inclusion"],
                "weighting": parameters["weighting"],
                "stimulus_columns": parameters["stimulus_columns"],
                "timing_resolution_seconds": parameters["timing_resolution_seconds"],
            },
        )
    )

    factorization_dir = step_directory("factorization")
    low_rank_summary = factorization_dir / "low-rank-summary.json"
    temporal_listing = factorization_dir / "temporal-factors.json"

    def factorize() -> None:
        import nibabel as nib

        factorization_dir.mkdir(parents=True, exist_ok=True)
        eligibility = json.loads(eligibility_path.read_text(encoding="utf-8"))
        included = eligibility["included"]
        selected = [cfg.inputs.functional[int(record["run_index"])] for record in included]
        if cfg.inputs.domain == "surface":
            _, vertex_counts = surface_timeseries_shape(selected[0])
            n_locations = sum(vertex_counts)
            spatial_layout = vertex_counts
            first = None
            reference_affine = None
        else:
            first = nib.load(str(selected[0][0]))
            spatial_layout = tuple(int(value) for value in first.shape[:3])
            n_locations = int(np.prod(spatial_layout))
            vertex_counts = ()
            reference_affine = first.affine

        def blocks():
            return _weighted_blocks(
                cfg, included, spatial_shape=spatial_layout, reference_affine=reference_affine
            )

        fit = fit_low_rank_correlation(
            blocks,
            n_locations=n_locations,
            dimensions=cfg.low_rank_options.dimensions,
            oversampling=cfg.low_rank_options.oversampling,
            power_iterations=cfg.low_rank_options.power_iterations,
            temporal_factor=True,
        )
        if fit.input_frames != int(eligibility["concatenated_frames"]):
            raise RuntimeError(
                f"Low-rank input yielded {fit.input_frames} frames; expected "
                f"{eligibility['concatenated_frames']}"
            )
        write_pseudo_timeseries(
            fit,
            paths["spatial_factor"],
            domain=cfg.inputs.domain,
            n_locations=n_locations,
            vertex_counts=vertex_counts,
            reference_image=first,
            scratch=factorization_dir / "spatial-factor.float32.dat",
            series_step_seconds=1.0,
        )
        assert fit.temporal_factor is not None
        written = []
        for record in included:
            run = cfg.inputs.functional[int(record["run_index"])]
            retained = load_retained_frame_mask(load_cleaned_run_metadata(run))
            block = fit.temporal_factor[int(record["start_frame"]) : int(record["stop_frame"])]
            block = block / np.sqrt(float(record["normalized_weight"]))
            table, sidecar = temporal_factor_paths(
                out, str(record["stem"]), cfg.inputs.space, cfg.inputs.smoothing_mm
            )
            atomic_write_text(table, _temporal_table(retained, block))
            atomic_write_json(sidecar, _temporal_sidecar(cfg, record, block.shape[1]))
            written.append({"stem": record["stem"], "table": str(table), "sidecar": str(sidecar)})
        current = {Path(entry[key]) for entry in written for key in ("table", "sidecar")}
        target = f"_space-{cfg.inputs.space}_smoothing-{cfg.inputs.smoothing_mm}mm_desc-"
        for path in out.iterdir():
            # Remove the tables of runs that this fit no longer includes.
            if (
                path.name.startswith(cfg.output.prefix.split("_", 1)[0] + "_")
                and f"{target}{TEMPORAL_FACTOR_DESCRIPTION}_" in path.name
                and path not in current
                and (path.is_file() or path.is_symlink())
            ):
                path.unlink()
        atomic_write_json(temporal_listing, {"runs": written})
        atomic_write_json(
            low_rank_summary,
            {
                "method": "randomized spectral approximation of weighted run correlations",
                "requested_dimensions": fit.requested_dimensions,
                "dimensions": fit.dimensions,
                "oversampling": cfg.low_rank_options.oversampling,
                "power_iterations": cfg.low_rank_options.power_iterations,
                "random_seed": fit.random_seed,
                "input_frames": fit.input_frames,
                "synthetic_frames": fit.synthetic_frames,
                "spatial_locations": n_locations,
                "valid_locations": fit.valid_locations,
                "zero_variance_locations": n_locations - fit.valid_locations,
                "realized_rank": fit.realized_rank,
                "retained_variance_fraction": fit.retained_variance_fraction,
                "eigenvalues": [float(value) for value in fit.eigenvalues],
                "standardization": "centered and unit sum of squares per spatial location",
                "synthetic_basis": "orthonormal zero-mean Helmert contrasts",
                "temporal_factor": (
                    "Q = U H / sqrt(k) with U = X V Lambda^(-1/2); each run's rows are "
                    "divided by the square root of its normalized weight"
                ),
            },
        )

    def validate_factorization() -> tuple[bool, str]:
        try:
            listing = json.loads(temporal_listing.read_text(encoding="utf-8"))
            complete = all(
                Path(entry[key]).is_file()
                for entry in listing["runs"]
                for key in ("table", "sidecar")
            )
        except (OSError, KeyError, TypeError, ValueError):
            complete = False
        return complete, (
            "isc temporal factors are present."
            if complete
            else "isc temporal factors are missing or unreadable."
        )

    steps.append(
        Step.python(
            name="Fit isc Low-Rank Factors",
            inputs=(*source_inputs, eligibility_path),
            outputs=(paths["spatial_factor"], low_rank_summary, temporal_listing),
            force=force,
            action=factorize,
            validate=validate_factorization,
            parameters={
                "weighting": parameters["weighting"],
                "low_rank_options": parameters["low_rank_options"],
            },
        )
    )

    def write_manifest() -> None:
        eligibility = json.loads(eligibility_path.read_text(encoding="utf-8"))
        compression = json.loads(low_rank_summary.read_text(encoding="utf-8"))
        listing = {
            entry["stem"]: entry
            for entry in json.loads(temporal_listing.read_text(encoding="utf-8"))["runs"]
        }
        import nibabel as nib

        image = nib.load(str(paths["spatial_factor"]))
        surface = cfg.inputs.domain == "surface"
        spatial_shape = list(image.shape[1:] if surface else image.shape[:3])
        published_frames = int(image.shape[0] if surface else image.shape[3])
        included = []
        for record in eligibility["included"]:
            entry = listing[record["stem"]]
            included.append(
                {
                    **record,
                    "temporal_factor": entry["table"],
                    "temporal_factor_sidecar": entry["sidecar"],
                }
            )
        payload = {
            "domain": cfg.inputs.domain,
            "space": cfg.inputs.space,
            "smoothing_fwhm_mm": cfg.inputs.smoothing_mm,
            "representation": "low_rank",
            "weighting": cfg.weighting,
            "definition": cfg.definition,
            "tasks": list(cfg.tasks),
            "stimulus_columns": list(cfg.stimulus_columns),
            "timing_resolution_seconds": cfg.timing_resolution_seconds,
            "standardization": STANDARDIZATION,
            "spatial_shape": spatial_shape,
            "concatenated_frames": eligibility["concatenated_frames"],
            "published_frames": published_frames,
            "low_rank": compression,
            "functional_runs": {
                "inclusion_policy": asdict(cfg.inclusion),
                "minimum_usable_runs": cfg.inclusion.minimum_usable_runs,
                "minimum_aggregate_retained_frames": cfg.inclusion.minimum_aggregate_retained_frames,
                "included": included,
                "skipped": [dict(record) for record in eligibility["skipped"]],
            },
            "outputs": {
                "spatial_factor": str(paths["spatial_factor"]),
                "temporal_factors": [record["temporal_factor"] for record in included],
            },
            "config": scientific_values("isc", parameters),
            "configuration_fingerprint": selected_configuration_fingerprint(),
            "output_metadata_contract": isc_output_contract(),
        }
        atomic_write_text(
            paths["manifest"],
            yaml.safe_dump(portable_public_payload(paths["manifest"], payload), sort_keys=False),
        )

    def validate_manifest() -> tuple[bool, str]:
        try:
            payload = resolve_public_payload(
                paths["manifest"],
                yaml.safe_load(paths["manifest"].read_text(encoding="utf-8")),
            )
            validate_isc_manifest(payload)
            files = [Path(payload["outputs"]["spatial_factor"])]
            for record in payload["functional_runs"]["included"]:
                files.extend(
                    (Path(record["temporal_factor"]), Path(record["temporal_factor_sidecar"]))
                )
            complete = all(path.is_file() and path.stat().st_size for path in files)
        except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError):
            complete = False
        return complete, (
            "isc publication is complete." if complete else "isc publication is incomplete."
        )

    steps.append(
        Step.python(
            name="Write isc Manifest",
            inputs=(
                paths["spatial_factor"],
                eligibility_path,
                config_snapshot,
                low_rank_summary,
                temporal_listing,
            ),
            outputs=(paths["manifest"],),
            force=force,
            action=write_manifest,
            validate=validate_manifest,
            completion_boundary=completion_boundary,
        )
    )
    return tuple(steps), {**paths, "temporal_factors": temporal_listing}


def build_module(
    cfg: ModuleConfig,
    runner: Runner,
    *,
    completion_boundary: bool = True,
) -> dict[str, Path]:
    """Add the subject graph to ``runner`` without executing it.

    Return the public outputs by name, with ``temporal_factors`` naming the
    work-directory listing of the per-run tables.
    """

    step_directory = runner.declare_work_root(cfg.output.work_directory)
    steps, paths = participant_steps(cfg, step_directory, completion_boundary=completion_boundary)
    for step in steps:
        runner.add_step(step)
    return paths
