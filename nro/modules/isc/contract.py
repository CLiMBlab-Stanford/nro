"""Semantic output contract for intersubject-correlation artifacts."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from nro.engine.artifact_metadata import validate_metadata_fields
from nro.engine.targets import smoothing_entity_value

ISC_MANIFEST_FIELDS = {
    "domain": "string",
    "space": "string",
    "smoothing_fwhm_mm": "integer",
    "representation": "string",
    "weighting": "string",
    "definition": "string",
    "tasks": "string_list",
    "stimulus_columns": "string_list",
    "timing_resolution_seconds": "number",
    "standardization": "string",
    "spatial_shape": "list",
    "concatenated_frames": "integer",
    "published_frames": "integer",
    "low_rank": "mapping",
    "functional_runs": "mapping",
    "functional_runs.inclusion_policy": "mapping",
    "functional_runs.minimum_usable_runs": "integer",
    "functional_runs.minimum_aggregate_retained_frames": "integer",
    "functional_runs.included": "list",
    "functional_runs.skipped": "list",
    "outputs": "mapping",
    "outputs.spatial_factor": "string",
    "outputs.temporal_factors": "list",
    "config": "mapping",
    "configuration_fingerprint": "nullable_string",
    "output_metadata_contract": "mapping",
}

ISC_LOW_RANK_FIELDS = {
    "method": "string",
    "requested_dimensions": "integer",
    "dimensions": "integer",
    "oversampling": "integer",
    "power_iterations": "integer",
    "random_seed": "integer",
    "input_frames": "integer",
    "synthetic_frames": "integer",
    "spatial_locations": "integer",
    "valid_locations": "integer",
    "zero_variance_locations": "integer",
    "realized_rank": "integer",
    "retained_variance_fraction": "number",
    "eigenvalues": "list",
    "standardization": "string",
    "synthetic_basis": "string",
    "temporal_factor": "string",
}

ISC_RUN_FIELDS = {
    "run_index": "integer",
    "stem": "string",
    "entities": "mapping",
    "repetition_time_seconds": "number",
    "total_frames": "integer",
    "retained_frames": "integer",
    "normalized_weight": "number",
    "start_frame": "integer",
    "stop_frame": "integer",
    "events": "nullable_string",
    "events_fingerprint": "nullable_string",
    "events_offset_seconds": "nullable_number",
    "temporal_factor": "string",
    "temporal_factor_sidecar": "string",
}

TEMPORAL_FACTOR_DESCRIPTION = "iscTemporal"
COMPONENT_PREFIX = "component_"


def isc_target_location(
    module_root: Path, sub_id: str, definition: str, space: str, smoothing_mm: int
) -> tuple[Path, str]:
    """Return one target's output directory and public prefix.

    Each definition has its own directory under the participant, because the
    per-run temporal factors are named after their runs.
    """

    directory = Path(module_root) / sub_id / f"isc-{definition}"
    prefix = (
        f"{sub_id}_isc-{definition}_space-{space}_smoothing-{smoothing_entity_value(smoothing_mm)}"
    )
    return directory, prefix


def isc_output_paths(directory: Path, prefix: str, domain: str) -> dict[str, Path]:
    """Return the fixed public outputs for one intersubject-correlation target."""

    suffix = ".dtseries.nii" if domain == "surface" else ".nii"
    return {
        "spatial_factor": Path(directory) / f"{prefix}_desc-iscSpatial_bold{suffix}",
        "manifest": Path(directory) / f"{prefix}_desc-isc_manifest.yaml",
        "index": Path(directory) / f"{prefix}_desc-iscIndex_manifest.json",
    }


def temporal_factor_paths(
    directory: Path, run_stem: str, space: str, smoothing_mm: int
) -> tuple[Path, Path]:
    """Return one run's temporal-factor table and its JSON sidecar."""

    stem = (
        f"{run_stem}_space-{space}_smoothing-{smoothing_entity_value(smoothing_mm)}"
        f"_desc-{TEMPORAL_FACTOR_DESCRIPTION}_timeseries"
    )
    return Path(directory) / f"{stem}.tsv", Path(directory) / f"{stem}.json"


def component_columns(count: int) -> list[str]:
    """Return the names of ``count`` temporal-factor component columns."""

    return [f"{COMPONENT_PREFIX}{index:03d}" for index in range(count)]


def isc_output_contract() -> dict[str, object]:
    """Return the public layout and required manifest fields."""

    return {
        "layout": "subject-isc-v1",
        "publication_manifest_fields": dict(ISC_MANIFEST_FIELDS),
        "low_rank_fields": dict(ISC_LOW_RANK_FIELDS),
        "run_fields": dict(ISC_RUN_FIELDS),
    }


def validate_isc_manifest(document: Mapping[str, object]) -> None:
    """Reject a manifest that omits required public metadata or disagrees with itself."""

    validate_metadata_fields(document, ISC_MANIFEST_FIELDS, label="isc manifest")
    if document["representation"] != "low_rank":
        raise ValueError(f"Unsupported isc representation: {document['representation']}")
    if document["weighting"] not in {"equal", "precision"}:
        raise ValueError(f"Unsupported isc weighting: {document['weighting']}")
    if not document["tasks"]:
        raise ValueError("isc manifest lists no matched tasks")
    low_rank = document["low_rank"]
    validate_metadata_fields(low_rank, ISC_LOW_RANK_FIELDS, label="isc low-rank metadata")
    if low_rank["synthetic_frames"] != low_rank["dimensions"] + 1:
        raise ValueError("Low-rank synthetic frame count must equal dimensions plus one")
    if low_rank["dimensions"] > low_rank["requested_dimensions"]:
        raise ValueError("Fitted low-rank dimensions exceed the requested ceiling")
    if low_rank["random_seed"] < 0:
        raise ValueError("Low-rank random seed must be nonnegative")
    if document["published_frames"] != low_rank["synthetic_frames"]:
        raise ValueError("Published and low-rank synthetic frame counts disagree")
    included = document["functional_runs"]["included"]
    for record in included:
        validate_metadata_fields(record, ISC_RUN_FIELDS, label="isc included run")
    if [record["temporal_factor"] for record in included] != document["outputs"][
        "temporal_factors"
    ]:
        raise ValueError("isc temporal-factor outputs disagree with the included runs")
    if (
        sum(int(record["retained_frames"]) for record in included)
        != document["concatenated_frames"]
    ):
        raise ValueError("isc retained frame counts disagree with the concatenated frames")
