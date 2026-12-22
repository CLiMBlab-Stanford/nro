"""Validate and represent individualized-network configuration."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path

from nro.definitions.network_references import LABELING_ASSIGNMENTS
from nro.definitions.schema import validate_parameters
from nro.definitions.store import main_configuration_factory
from nro.engine.paths import optional_path
from nro.engine.targets import DEFAULT_SMOOTHING_MM
from nro.modules.networks.references import reference_atlases

networks_default = partial(main_configuration_factory, "networks")


@dataclass(frozen=True)
class InputsConfig:
    """Selected feature source and anatomy needed for reference-map projection."""

    source: str
    source_manifest: Path
    features: Path
    spatial_reference: Path
    source_representation: str
    domain: str = "surface"
    space: str = "fsnative"
    smoothing_mm: int = DEFAULT_SMOOTHING_MM
    source_surfaces: tuple[Path, ...] = ()
    anatomical_manifest: Path | None = None
    anatomical_reference: Path | None = None
    mni_to_t1w_transform: Path | None = None
    # Native left and right white, pial, and registration-sphere surfaces, in
    # that order, which carry surface references to native targets.
    labeling_surfaces: tuple[Path, ...] = ()
    wb_command: str | None = None


@dataclass(frozen=True)
class ConnectivityConfig:
    """Weight transformation and sparsification controls for candidate-network estimation."""

    transform: str = field(default_factory=networks_default("connectivity", "transform"))
    minimum_weight: float = field(
        default_factory=networks_default("connectivity", "minimum_weight")
    )
    percentile_cutoff: float | None = field(
        default_factory=networks_default("connectivity", "percentile_cutoff")
    )


@dataclass(frozen=True)
class IcaConfig:
    """ICA component count, sign-tail normalization, and solver controls."""

    n_networks: int = field(default_factory=networks_default("ica", "n_networks"))
    random_seed: int | None = field(default_factory=networks_default("ica", "random_seed"))
    max_iterations: int = field(default_factory=networks_default("ica", "max_iterations"))
    tolerance: float = field(default_factory=networks_default("ica", "tolerance"))
    upper_quantile: float = field(default_factory=networks_default("ica", "upper_quantile"))


@dataclass(frozen=True)
class FeatureReductionConfig:
    """Bound the common feature dimension before ICA or clustering."""

    maximum_dimensions: int = field(
        default_factory=networks_default("feature_reduction", "maximum_dimensions")
    )
    oversampling: int = field(default_factory=networks_default("feature_reduction", "oversampling"))
    power_iterations: int = field(
        default_factory=networks_default("feature_reduction", "power_iterations")
    )
    random_seed: int | None = field(
        default_factory=networks_default("feature_reduction", "random_seed")
    )


@dataclass(frozen=True)
class ClusteringConfig:
    """Repeated mini-batch k-means controls for continuous feature profiles."""

    n_networks: int = field(default_factory=networks_default("clustering", "n_networks"))
    repetitions: int = field(default_factory=networks_default("clustering", "repetitions"))
    random_seed: int | None = field(default_factory=networks_default("clustering", "random_seed"))
    n_init: int = field(default_factory=networks_default("clustering", "n_init"))
    max_iterations: int = field(default_factory=networks_default("clustering", "max_iterations"))
    batch_size: int = field(default_factory=networks_default("clustering", "batch_size"))
    max_no_improvement: int | None = field(
        default_factory=networks_default("clustering", "max_no_improvement")
    )
    reassignment_ratio: float = field(
        default_factory=networks_default("clustering", "reassignment_ratio")
    )


@dataclass(frozen=True)
class OslomConfig:
    """OSLOM executable, graph interpretation, initialization, repetitions, and timeout."""

    executable: Path | None = field(
        default_factory=networks_default("oslom", "executable", converter=optional_path)
    )
    initialization: str = field(default_factory=networks_default("oslom", "initialization"))
    initial_partition: Path | None = field(
        default_factory=networks_default("oslom", "initial_partition", converter=optional_path)
    )
    leiden_resolution: float = field(default_factory=networks_default("oslom", "leiden_resolution"))
    leiden_iterations: int = field(default_factory=networks_default("oslom", "leiden_iterations"))
    leiden_seed: int | None = field(default_factory=networks_default("oslom", "leiden_seed"))
    weighted: bool = field(default_factory=networks_default("oslom", "weighted"))
    directed: bool = field(default_factory=networks_default("oslom", "directed"))
    significance: float = field(default_factory=networks_default("oslom", "significance"))
    repetitions: int = field(default_factory=networks_default("oslom", "repetitions"))
    internal_runs: int = field(default_factory=networks_default("oslom", "internal_runs"))
    hierarchical_runs: int = field(default_factory=networks_default("oslom", "hierarchical_runs"))
    extra_args: tuple[str, ...] = field(
        default_factory=networks_default("oslom", "extra_args", converter=tuple)
    )
    timeout_seconds: int | None = field(
        default_factory=networks_default("oslom", "timeout_seconds")
    )


@dataclass(frozen=True)
class ConsensusConfig:
    """Assignment, homelessness, and replicate-overlap matching thresholds."""

    assignment_threshold: float = field(
        default_factory=networks_default("consensus", "assignment_threshold")
    )
    homeless_threshold: float = field(
        default_factory=networks_default("consensus", "homeless_threshold")
    )
    minimum_match_jaccard: float = field(
        default_factory=networks_default("consensus", "minimum_match_jaccard")
    )


@dataclass(frozen=True)
class LabelingConfig:
    """Whether and how to label networks from references, and how many candidates to retain."""

    enabled: bool = field(default_factory=networks_default("labeling", "enabled"))
    assignment: str = field(default_factory=networks_default("labeling", "assignment"))
    candidates_per_reference: int = field(
        default_factory=networks_default("labeling", "candidates_per_reference")
    )
    references: tuple[str, ...] = field(default_factory=networks_default("labeling", "references"))

    def __post_init__(self) -> None:
        object.__setattr__(self, "references", tuple(self.references))


@dataclass(frozen=True)
class OutputConfig:
    """Network publication/work directories, filename prefix, and overwrite policy."""

    directory: Path
    work_directory: Path
    prefix: str
    overwrite: bool = field(default_factory=networks_default("overwrite"))


@dataclass(frozen=True)
class ModuleConfig:
    """Complete network inputs, strategy, algorithm settings, labeling, and output policy."""

    inputs: InputsConfig
    output: OutputConfig
    connectivity_source: str = field(default_factory=networks_default("connectivity_source"))
    parcellation_strategy: str = field(default_factory=networks_default("parcellation_strategy"))
    feature_reduction: FeatureReductionConfig = field(default_factory=FeatureReductionConfig)
    ica: IcaConfig = field(default_factory=IcaConfig)
    clustering: ClusteringConfig = field(default_factory=ClusteringConfig)
    oslom: OslomConfig = field(default_factory=OslomConfig)
    connectivity: ConnectivityConfig = field(default_factory=ConnectivityConfig)
    consensus: ConsensusConfig = field(default_factory=ConsensusConfig)
    labeling: LabelingConfig = field(default_factory=LabelingConfig)


def validate_config(cfg: ModuleConfig) -> None:
    """Reject unsupported domains, missing input resources, and inconsistent algorithm settings."""
    required_inputs = [
        cfg.inputs.source_manifest,
        cfg.inputs.features,
        cfg.inputs.spatial_reference,
    ]
    required_inputs.extend(cfg.inputs.source_surfaces)
    missing_inputs = [str(path) for path in required_inputs if not path.is_file()]
    if missing_inputs:
        raise FileNotFoundError("Missing networks input(s): " + ", ".join(missing_inputs))
    if cfg.inputs.domain not in {"surface", "volume"}:
        raise ValueError("Networks input domain must be surface or volume")
    if cfg.inputs.smoothing_mm < 0:
        raise ValueError("Networks input smoothing_mm must be nonnegative")
    if cfg.inputs.domain == "surface" and len(cfg.inputs.source_surfaces) not in {1, 2}:
        raise ValueError("Networks requires one surface or an ordered left/right pair")
    if cfg.inputs.domain == "volume" and cfg.inputs.source_surfaces:
        raise ValueError("Volumetric networks do not accept source surfaces")
    validate_parameters(
        "networks",
        {
            "connectivity_source": cfg.connectivity_source,
            "parcellation_strategy": cfg.parcellation_strategy,
            **{
                name: asdict(getattr(cfg, name))
                for name in (
                    "feature_reduction",
                    "connectivity",
                    "ica",
                    "clustering",
                    "oslom",
                    "consensus",
                    "labeling",
                )
            },
        },
    )
    if cfg.labeling.enabled:
        reference_atlases(cfg.labeling.references)
    if cfg.inputs.source != cfg.connectivity_source:
        raise ValueError("Networks input source differs from connectivity_source")
    if not cfg.labeling.enabled:
        return
    kinds = {atlas.kind for atlas in reference_atlases(cfg.labeling.references)}
    native = cfg.inputs.space in {"T1w", "fsnative", "MNI152NLin2009cAsym"}
    needs_transform = ("volume" in kinds and cfg.inputs.space in {"T1w", "fsnative"}) or (
        "surface" in kinds and cfg.inputs.space == "MNI152NLin2009cAsym"
    )
    needs_reference = "volume" in kinds and cfg.inputs.space in {"T1w", "fsnative"}
    needs_surfaces = "surface" in kinds and native
    if "surface" in kinds and not cfg.inputs.wb_command:
        raise ValueError("Labeling with surface references requires Connectome Workbench")
    if (
        (needs_transform or needs_reference or needs_surfaces)
        and cfg.inputs.anatomical_manifest is None
        or (needs_transform and cfg.inputs.mni_to_t1w_transform is None)
        or (needs_reference and cfg.inputs.anatomical_reference is None)
    ):
        raise ValueError(
            f"Heuristic labeling in space-{cfg.inputs.space} requires an anatomical "
            "manifest that provides the reference image and MNI-to-T1w transform"
        )
    if needs_surfaces and len(cfg.inputs.labeling_surfaces) != 6:
        raise ValueError(
            f"Heuristic labeling in space-{cfg.inputs.space} requires native white, pial, "
            "and registration-sphere surfaces for both hemispheres"
        )
    if cfg.labeling.assignment not in LABELING_ASSIGNMENTS:
        raise ValueError(f"Unknown network-labeling assignment: {cfg.labeling.assignment}")
    missing_anatomical = [
        str(path)
        for path in (
            cfg.inputs.anatomical_manifest,
            cfg.inputs.anatomical_reference,
            cfg.inputs.mni_to_t1w_transform,
            *cfg.inputs.labeling_surfaces,
        )
        if path is not None and not path.is_file()
    ]
    if missing_anatomical:
        raise FileNotFoundError(
            "Missing anatomical labeling input(s): " + ", ".join(missing_anatomical)
        )
