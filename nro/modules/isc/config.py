"""Typed configuration for the intersubject-correlation module."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path

from nro.definitions.schema import validate_parameters
from nro.definitions.store import main_configuration_factory
from nro.engine.targets import DEFAULT_SMOOTHING_MM

from .definitions import DEFAULT_STIMULUS_COLUMNS, DEFAULT_TIMING_RESOLUTION_SECONDS

isc_default = partial(main_configuration_factory, "isc")


@dataclass(frozen=True)
class InputsConfig:
    """Cleaned runs, their source identity, and the target of one output.

    The tuples run in parallel: entry ``i`` of each describes the same run.
    ``events`` holds the source events table of each run, or None when the run
    has none.
    """

    functional: tuple[tuple[Path, ...], ...]
    temporal_masks: tuple[Path, ...]
    run_stems: tuple[str, ...]
    run_entities: tuple[Mapping[str, str], ...]
    events: tuple[Path | None, ...]
    domain: str
    space: str
    smoothing_mm: int = DEFAULT_SMOOTHING_MM


@dataclass(frozen=True)
class InclusionConfig:
    """Sidecar-based thresholds for admitting cleaned runs."""

    minimum_retained_frames: int = field(
        default_factory=isc_default("inclusion", "minimum_retained_frames")
    )
    minimum_retained_fraction: float = field(
        default_factory=isc_default("inclusion", "minimum_retained_fraction")
    )
    minimum_residual_design_dof: int = field(
        default_factory=isc_default("inclusion", "minimum_residual_design_dof")
    )
    minimum_participation_effective_rank: float = field(
        default_factory=isc_default("inclusion", "minimum_participation_effective_rank")
    )
    maximum_dominant_temporal_variance_fraction: float = field(
        default_factory=isc_default("inclusion", "maximum_dominant_temporal_variance_fraction")
    )
    minimum_usable_runs: int = field(
        default_factory=isc_default("inclusion", "minimum_usable_runs")
    )
    minimum_aggregate_retained_frames: int = field(
        default_factory=isc_default("inclusion", "minimum_aggregate_retained_frames")
    )


@dataclass(frozen=True)
class OutputConfig:
    """Public and private destinations for one module work item."""

    directory: Path
    work_directory: Path
    prefix: str
    overwrite: bool = field(default_factory=isc_default("overwrite"))


@dataclass(frozen=True)
class LowRankConfig:
    """Controls for the randomized low-rank factorization."""

    dimensions: int = field(default_factory=isc_default("low_rank_options", "dimensions"))
    oversampling: int = field(default_factory=isc_default("low_rank_options", "oversampling"))
    power_iterations: int = field(
        default_factory=isc_default("low_rank_options", "power_iterations")
    )


@dataclass(frozen=True)
class ModuleConfig:
    """Complete intersubject-correlation module configuration."""

    inputs: InputsConfig
    output: OutputConfig
    definition: str
    """The name of the isc definition that supplies the matched tasks."""
    tasks: tuple[str, ...]
    inclusion: InclusionConfig = field(default_factory=InclusionConfig)
    low_rank_options: LowRankConfig = field(default_factory=LowRankConfig)
    weighting: str = field(default_factory=isc_default("weighting"))
    stimulus_columns: tuple[str, ...] = DEFAULT_STIMULUS_COLUMNS
    timing_resolution_seconds: float = DEFAULT_TIMING_RESOLUTION_SECONDS


def method_parameters(cfg: ModuleConfig) -> dict[str, object]:
    """Return the values that come from the ``isc`` configuration, in schema form."""

    return {
        "inclusion": asdict(cfg.inclusion),
        "weighting": cfg.weighting,
        "low_rank_options": asdict(cfg.low_rank_options),
    }


def scientific_parameters(cfg: ModuleConfig) -> dict[str, object]:
    """Return the method settings and the definition values that change results."""

    return {
        **method_parameters(cfg),
        "tasks": list(cfg.tasks),
        "stimulus_columns": list(cfg.stimulus_columns),
        "timing_resolution_seconds": cfg.timing_resolution_seconds,
    }


def validate_config(cfg: ModuleConfig) -> None:
    """Reject incomplete targets, empty task lists, and invalid settings."""

    if cfg.inputs.domain not in {"surface", "volume"}:
        raise ValueError("inputs.domain must be 'surface' or 'volume'")
    if not cfg.tasks:
        raise ValueError(f"isc definition {cfg.definition} lists no matched tasks")
    if not cfg.inputs.functional:
        raise ValueError("At least one cleaned functional run is required")
    count = len(cfg.inputs.functional)
    if any(
        len(values) != count
        for values in (
            cfg.inputs.temporal_masks,
            cfg.inputs.run_stems,
            cfg.inputs.run_entities,
            cfg.inputs.events,
        )
    ):
        raise ValueError("Each cleaned run needs one mask, stem, entity set, and events entry")
    if cfg.timing_resolution_seconds <= 0:
        raise ValueError("timing_resolution_seconds must be positive")
    validate_parameters("isc", method_parameters(cfg))
