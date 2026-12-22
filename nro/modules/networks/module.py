"""Construct the complete individualized-networks runner graph."""

from __future__ import annotations

import csv
import json
import logging
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import yaml

from nro.definitions.schema import scientific_values
from nro.engine.cifti import (
    load_dlabel,
    validate_indexed_cifti_sidecar,
    write_indexed_cifti_sidecar,
)
from nro.engine.images import write_cifti_dense_scalar
from nro.engine.io import (
    atomic_save_npz,
    atomic_write_text,
    json_path_default,
    manifest_value,
)
from nro.engine.references import portable_public_payload, resolve_public_payload
from nro.orchestration.runner import Runner, write_completion_breadcrumb
from nro.orchestration.runner_graph import Step
from nro.orchestration.runtime import selected_configuration_fingerprint

from . import work_layout
from .adjacency import load_adjacency, pconn_to_adjacency, save_adjacency
from .clustering import clustering_membership
from .config import ModuleConfig, validate_config
from .consensus import membership_stability
from .contract import (
    networks_output_contract,
    validate_network_label_metadata,
    validate_network_manifest,
)
from .features import (
    dynconn_features,
    informative_dimensions,
    load_reduced_features,
    reduce_features,
)
from .ica import ICA_READOUTS, ICA_STRATEGIES, ica_membership
from .labeling import (
    network_map_names,
    project_references_to_cifti,
    rank_reference_candidates,
)
from .leiden import leiden_partition, write_hint
from .oslom import parse_tp, resolve_oslom_executable, run_oslom, write_oslom_graph
from .paths import fixed_output_paths
from .references import LABELING_REFERENCES_VERSION, reference_digests, reference_paths

LOG = logging.getLogger(__name__)


def _load_microparcellation_inputs(cfg: ModuleConfig):
    import nibabel as nib

    labels, vertex_counts = load_dlabel(cfg.inputs.spatial_reference)
    dlabel = nib.load(str(cfg.inputs.spatial_reference))
    pconn = nib.load(str(cfg.inputs.features))
    brain_axis = dlabel.header.get_axis(1)
    parcel_axes = (pconn.header.get_axis(0), pconn.header.get_axis(1))
    if parcel_axes[0] != parcel_axes[1]:
        raise ValueError("Microparcel connectivity row and column mappings differ")
    parcel_axis = parcel_axes[0]
    n_microparcels = int(pconn.shape[0])
    active = labels >= 0
    represented = np.unique(labels[active])
    expected = np.arange(n_microparcels)
    if not np.array_equal(represented, expected):
        raise ValueError(
            f"Microparcel assignments do not match adjacency indices 0..{n_microparcels - 1}"
        )
    label_axis = dlabel.header.get_axis(0)
    label_table = label_axis.label[0]
    expected_names = np.asarray([label_table[index + 1][0] for index in expected])
    if not np.array_equal(parcel_axis.name, expected_names):
        raise ValueError("Microparcellation dlabel and pconn parcel names or order differ")
    expected_voxels: list[np.ndarray] = [np.empty((0, 3), dtype=np.int64) for _ in expected]
    expected_vertices: list[dict[str, np.ndarray]] = [{} for _ in expected]
    for structure, structure_slice, _ in brain_axis.iter_structures():
        local_labels = labels[structure_slice]
        active_local = local_labels >= 0
        if not np.any(active_local):
            continue
        parcel_ids = local_labels[active_local]
        order = np.argsort(parcel_ids, kind="stable")
        parcel_ids = parcel_ids[order]
        starts = np.r_[0, np.flatnonzero(np.diff(parcel_ids)) + 1]
        stops = np.r_[starts[1:], len(parcel_ids)]
        voxels = np.asarray(brain_axis.voxel[structure_slice], dtype=np.int64)[active_local][order]
        vertices = np.asarray(brain_axis.vertex[structure_slice], dtype=np.int64)[active_local][
            order
        ]
        for start, stop in zip(starts, stops):
            parcel = int(parcel_ids[start])
            parcel_voxels = voxels[start:stop]
            parcel_voxels = parcel_voxels[parcel_voxels[:, 0] >= 0]
            if len(parcel_voxels):
                expected_voxels[parcel] = parcel_voxels
            parcel_vertices = vertices[start:stop]
            parcel_vertices = parcel_vertices[parcel_vertices >= 0]
            if len(parcel_vertices):
                expected_vertices[parcel][str(structure)] = parcel_vertices

    for parcel in expected:
        actual_voxels = np.asarray(parcel_axis.voxels[parcel], dtype=np.int64).reshape(-1, 3)
        if not np.array_equal(actual_voxels, expected_voxels[parcel]):
            raise ValueError(
                f"Microparcellation dlabel and pconn voxel mapping differ for parcel {parcel + 1}"
            )
        actual_vertices = parcel_axis.vertices[parcel]
        if set(actual_vertices) != set(expected_vertices[parcel]) or any(
            not np.array_equal(np.asarray(actual_vertices[key]), value)
            for key, value in expected_vertices[parcel].items()
        ):
            raise ValueError(
                f"Microparcellation dlabel and pconn surface mapping differ for parcel {parcel + 1}"
            )
    return labels, active, vertex_counts, n_microparcels


def _write_volume_brain_model_reference(source: Path, output: Path, active: np.ndarray) -> None:
    """Write a private CIFTI reference for active locations in a dynconn volume."""

    import nibabel as nib

    image = nib.load(str(source))
    shape = tuple(int(value) for value in image.shape[:3])
    mask = np.asarray(active, dtype=bool).reshape(shape)
    brain_axis = nib.cifti2.BrainModelAxis.from_mask(mask, affine=image.affine)
    scalar_axis = nib.cifti2.ScalarAxis(["spatial reference"])
    header = nib.cifti2.Cifti2Header.from_axes((scalar_axis, brain_axis))
    output.parent.mkdir(parents=True, exist_ok=True)
    from nro.engine.io import atomic_output_path

    with atomic_output_path(output) as staged:
        nib.save(
            nib.Cifti2Image(
                np.zeros((1, len(brain_axis)), dtype=np.float32),
                header=header,
                dtype=np.float32,
            ),
            str(staged),
        )


NetworkOutputs = dict[str, Path | tuple[Path, ...] | list[Path | tuple[Path, Path]]]


def build_module(
    cfg: ModuleConfig,
    runner: Runner,
    *,
    completion_boundary: bool = True,
) -> NetworkOutputs:
    """Build the complete networks DAG without checking freshness or running work."""
    validate_config(cfg)
    out = cfg.output.directory
    work = cfg.output.work_directory
    step_directory = runner.declare_work_root(work, move=work_layout.move)
    manifest_path = fixed_output_paths(out, cfg.output.prefix)["manifest"]
    publication_breadcrumb = out / f".{cfg.output.prefix}_complete"
    labeling_inputs = reference_paths(cfg.labeling.references) if cfg.labeling.enabled else ()
    # The anatomical manifest resolves these paths before graph construction.
    # Track only the concrete products used for labeling so unrelated anatomy
    # additions do not invalidate network estimation.
    source_inputs = tuple(
        dict.fromkeys(
            (
                cfg.inputs.source_manifest,
                cfg.inputs.features,
                cfg.inputs.spatial_reference,
                *cfg.inputs.source_surfaces,
                *cfg.inputs.labeling_surfaces,
                *(
                    (cfg.inputs.anatomical_reference,)
                    if cfg.inputs.anatomical_reference is not None
                    else ()
                ),
                *(
                    (cfg.inputs.mni_to_t1w_transform,)
                    if cfg.inputs.mni_to_t1w_transform is not None
                    else ()
                ),
                *labeling_inputs,
            )
        )
    )

    def recorded_paths(value):
        if isinstance(value, str):
            yield Path(value)
        elif isinstance(value, dict):
            for item in value.values():
                yield from recorded_paths(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                yield from recorded_paths(item)

    def validate_recorded_publication(
        manifest: dict[str, object], *, check_completion_time: bool
    ) -> tuple[bool, str, dict[str, object]]:
        recorded_outputs = manifest.get("outputs") or {}
        if not isinstance(recorded_outputs, dict) or not recorded_outputs:
            return False, "Networks publication manifest has no output inventory.", {}
        recorded = tuple(recorded_paths(recorded_outputs))
        if not recorded:
            return False, "Networks publication manifest has no output inventory.", recorded_outputs
        escaped: list[str] = []
        for path in recorded:
            try:
                path.resolve(strict=False).relative_to(out.resolve(strict=False))
            except ValueError:
                escaped.append(str(path))
        if escaped:
            return (
                False,
                "Networks publication inventory escapes its owned directory: " + ", ".join(escaped),
                recorded_outputs,
            )
        missing = [str(path) for path in recorded if not path.is_file() or path.stat().st_size == 0]
        if missing:
            return (
                False,
                "Networks publication is missing recorded output(s): " + ", ".join(missing),
                recorded_outputs,
            )
        if check_completion_time:
            completion_ns = publication_breadcrumb.stat().st_mtime_ns
            changed = [str(path) for path in recorded if path.stat().st_mtime_ns > completion_ns]
            if changed:
                return (
                    False,
                    "Networks publication member changed after completion: " + ", ".join(changed),
                    recorded_outputs,
                )
        return (
            True,
            "Networks publication and its complete output inventory are valid.",
            recorded_outputs,
        )

    adjacency_path = step_directory("inputs") / f"{cfg.output.prefix}_adjacency.npz"
    feature_path = step_directory("inputs") / f"{cfg.output.prefix}_features.npy"
    feature_summary_path = step_directory("inputs") / f"{cfg.output.prefix}_feature_reduction.json"
    volume_reference_path = (
        step_directory("inputs") / f"{cfg.output.prefix}_spatial_reference.dscalar.nii"
    )
    spatial_reference_path = (
        volume_reference_path
        if cfg.inputs.source == "dynconn" and cfg.inputs.domain == "volume"
        else cfg.inputs.spatial_reference
    )
    input_state_path = step_directory("inputs") / f"{cfg.output.prefix}_input_state.npz"
    network_validation_path = (
        step_directory("input-validation") / f"{cfg.output.prefix}_network_validation.json"
    )
    network_state_path = (
        step_directory("membership") / f"{cfg.output.prefix}_network_membership.npz"
    )
    labeling_path = step_directory("labels") / f"{cfg.output.prefix}_network_labels.json"
    strategy_outputs: list[Path] = []
    private_outputs = [input_state_path, network_validation_path, network_state_path, labeling_path]
    if cfg.inputs.source == "microparcellation":
        private_outputs.append(adjacency_path)
    if cfg.parcellation_strategy != "oslom":
        private_outputs.extend((feature_path, feature_summary_path))
    if spatial_reference_path == volume_reference_path:
        private_outputs.append(volume_reference_path)

    initialization_breadcrumb = step_directory("initialize") / "initialized.complete"
    validation_path = step_directory("configuration") / f"{cfg.output.prefix}_validated_config.json"
    config_payload = scientific_values("networks", asdict(cfg))
    validation_text = json.dumps(config_payload, default=json_path_default, sort_keys=True) + "\n"

    def validate_and_record_config() -> None:
        validate_config(cfg)
        atomic_write_text(validation_path, validation_text)

    def validate_recorded_config() -> tuple[bool, str]:
        try:
            recorded = json.loads(validation_path.read_text(encoding="utf-8"))
            matches = scientific_values("networks", recorded) == json.loads(validation_text)
        except (OSError, ValueError, TypeError):
            matches = False
        return matches, (
            "Recorded networks configuration matches the requested workflow."
            if matches
            else "Recorded networks configuration differs from the requested workflow."
        )

    runner.add_step(
        Step.python(
            name="Validate Networks Configuration",
            outputs=(validation_path,),
            inputs=source_inputs,
            force=bool(cfg.output.overwrite),
            action=validate_and_record_config,
            validate=validate_recorded_config,
        )
    )

    def initialize_outputs() -> None:
        work.mkdir(parents=True, exist_ok=True)
        write_completion_breadcrumb(initialization_breadcrumb, "Networks output initialized\n")

    runner.add_step(
        Step.python(
            name="Initialize Networks Outputs",
            outputs=(initialization_breadcrumb,),
            action=initialize_outputs,
        )
    )

    def transform_inputs() -> None:
        if cfg.inputs.source == "microparcellation":
            labels, mask, vertex_counts, n_microparcels_local = _load_microparcellation_inputs(cfg)
            adjacency_local, percentile_weight_local = pconn_to_adjacency(
                cfg.inputs.features,
                transform=cfg.connectivity.transform,
                minimum_weight=cfg.connectivity.minimum_weight,
                percentile_cutoff=cfg.connectivity.percentile_cutoff,
            )
            LOG.info("Saving sparse network adjacency to %s", adjacency_path)
            save_adjacency(adjacency_path, adjacency_local)
            feature_matrix = adjacency_local + adjacency_local.T
            feature_active = np.ones(n_microparcels_local, dtype=bool)
            n_source_locations = n_microparcels_local
        else:
            feature_matrix, feature_active, vertex_counts = dynconn_features(
                cfg.inputs.features, cfg.inputs.domain
            )
            percentile_weight_local = None
            n_microparcels_local = -1
            n_source_locations = int(feature_matrix.shape[0])
            if cfg.inputs.domain == "surface":
                mask = feature_active
                labels = np.full(len(mask), -1, dtype=np.int64)
                labels[mask] = np.arange(int(mask.sum()), dtype=np.int64)
            else:
                _write_volume_brain_model_reference(
                    cfg.inputs.spatial_reference, volume_reference_path, feature_active
                )
                labels = np.arange(int(feature_active.sum()), dtype=np.int64)
                mask = np.ones(len(labels), dtype=bool)
        if cfg.parcellation_strategy != "oslom":
            summary = reduce_features(
                feature_matrix,
                feature_active,
                cfg.feature_reduction,
                feature_path,
                informative_dimensions=informative_dimensions(cfg),
            )
            atomic_write_text(feature_summary_path, json.dumps(summary, indent=2) + "\n")
        atomic_save_npz(
            input_state_path,
            compressed=True,
            labels=np.asarray(labels, dtype=np.int64),
            mask=np.asarray(mask, dtype=np.uint8),
            vertex_counts=np.asarray(vertex_counts, dtype=np.int64),
            n_microparcels=np.asarray([n_microparcels_local], dtype=np.int64),
            n_source_locations=np.asarray([n_source_locations], dtype=np.int64),
            percentile_weight=np.asarray(
                [np.nan if percentile_weight_local is None else percentile_weight_local],
                dtype=np.float64,
            ),
        )

    transform_outputs = [input_state_path]
    if cfg.inputs.source == "microparcellation":
        transform_outputs.append(adjacency_path)
    if cfg.parcellation_strategy != "oslom":
        transform_outputs.extend((feature_path, feature_summary_path))
    if spatial_reference_path == volume_reference_path:
        transform_outputs.append(volume_reference_path)
    runner.add_step(
        Step.python(
            name="Load and Transform Network Inputs",
            outputs=tuple(transform_outputs),
            inputs=source_inputs + (initialization_breadcrumb,),
            force=bool(cfg.output.overwrite),
            action=transform_inputs,
            parameters={
                "connectivity_source": cfg.connectivity_source,
                "source_representation": cfg.inputs.source_representation,
                **(
                    {"connectivity": config_payload["connectivity"]}
                    if cfg.inputs.source == "microparcellation"
                    else {}
                ),
                **(
                    {"feature_reduction": config_payload["feature_reduction"]}
                    if cfg.parcellation_strategy != "oslom"
                    else {}
                ),
            },
        )
    )

    def validate_network_inputs() -> None:
        with np.load(input_state_path, allow_pickle=False) as state:
            n_microparcels = int(state["n_microparcels"][0])
            n_source_locations = int(state["n_source_locations"][0])
            percentile_value = float(state["percentile_weight"][0])
        percentile_weight = None if np.isnan(percentile_value) else percentile_value
        edge_count = None
        possible_edges = None
        if cfg.inputs.source == "microparcellation":
            possible_edges = n_microparcels * (n_microparcels - 1) // 2
            edge_count = int(load_adjacency(adjacency_path).nnz)
            if percentile_weight is not None:
                LOG.info(
                    "Connectivity percentile cutoff P%g corresponds to weight >= %.9g",
                    cfg.connectivity.percentile_cutoff,
                    percentile_weight,
                )
            LOG.info(
                "Sparsified network adjacency has %d nodes and %d edges (%.2f%% density)",
                n_microparcels,
                edge_count,
                100.0 * edge_count / possible_edges if possible_edges else 0.0,
            )
            if edge_count == 0:
                raise ValueError("No graph edges survived connectivity thresholding")
        if cfg.parcellation_strategy != "oslom":
            features = load_reduced_features(feature_path)
            requested_networks = (
                cfg.ica.n_networks
                if cfg.parcellation_strategy in ICA_STRATEGIES
                else cfg.clustering.n_networks
            )
            if min(features.shape) <= requested_networks:
                raise ValueError("Too few active spatial locations for network estimation")
        atomic_write_text(
            network_validation_path,
            json.dumps(
                {
                    "connectivity_source": cfg.connectivity_source,
                    "source_representation": cfg.inputs.source_representation,
                    "source_locations": n_source_locations,
                    "edge_count": edge_count,
                    "possible_edges": possible_edges,
                }
            )
            + "\n",
        )

    runner.add_step(
        Step.python(
            name="Validate Network Inputs",
            outputs=(network_validation_path,),
            inputs=tuple(transform_outputs),
            force=bool(cfg.output.overwrite),
            action=validate_network_inputs,
        )
    )
    if cfg.parcellation_strategy in ICA_STRATEGIES:

        def compute_ica() -> None:
            with np.load(input_state_path, allow_pickle=False) as state:
                labels = np.asarray(state["labels"], dtype=np.int64)
                mask = np.asarray(state["mask"], dtype=bool)
            membership = ica_membership(
                load_reduced_features(feature_path),
                cfg.ica,
                readout=ICA_READOUTS[cfg.parcellation_strategy],
            )
            vertex_membership = np.zeros((len(labels), membership.shape[1]), dtype=np.float32)
            vertex_membership[mask] = membership[labels[mask]]
            atomic_save_npz(
                network_state_path,
                compressed=True,
                vertex_stability=vertex_membership,
                vertex_homeless=np.zeros(len(labels), dtype=np.float32),
                vertex_overlap=np.zeros(len(labels), dtype=np.float32),
                ref_idx=np.asarray([-1], dtype=np.int64),
            )

        runner.add_step(
            Step.python(
                name="Estimate ICA Networks",
                outputs=(network_state_path,),
                inputs=(feature_path, input_state_path, network_validation_path),
                force=bool(cfg.output.overwrite),
                action=compute_ica,
                # Loading maps keep their original parameters so existing ICA
                # outputs stay fresh.
                parameters={
                    **config_payload["ica"],
                    **(
                        {"readout": "correlation"}
                        if cfg.parcellation_strategy == "ica_correlation"
                        else {}
                    ),
                },
            )
        )
    elif cfg.parcellation_strategy == "clustering":
        clustering_evaluation_path = (
            step_directory("membership") / f"{cfg.output.prefix}_clustering_evaluation.json"
        )
        strategy_outputs.append(clustering_evaluation_path)

        def compute_clustering() -> None:
            with np.load(input_state_path, allow_pickle=False) as state:
                labels = np.asarray(state["labels"], dtype=np.int64)
                mask = np.asarray(state["mask"], dtype=bool)
            membership, inertias = clustering_membership(
                load_reduced_features(feature_path), cfg.clustering
            )
            vertex_membership = np.zeros((len(labels), membership.shape[1]), dtype=np.float32)
            vertex_membership[mask] = membership[labels[mask]]
            atomic_save_npz(
                network_state_path,
                compressed=True,
                vertex_stability=vertex_membership,
                vertex_homeless=np.zeros(len(labels), dtype=np.float32),
                vertex_overlap=np.zeros(len(labels), dtype=np.float32),
                ref_idx=np.asarray([-1], dtype=np.int64),
            )
            atomic_write_text(
                clustering_evaluation_path,
                json.dumps(
                    {
                        "fit_inertias_best_to_worst": inertias.tolist(),
                        "alignment_reference": "lowest-inertia fit",
                    },
                    indent=2,
                )
                + "\n",
            )

        runner.add_step(
            Step.python(
                name="Estimate Clustered Networks",
                outputs=(network_state_path, clustering_evaluation_path),
                inputs=(feature_path, input_state_path, network_validation_path),
                force=bool(cfg.output.overwrite),
                action=compute_clustering,
                parameters=config_payload["clustering"],
            )
        )
    else:
        graph_path = step_directory("oslom-graph") / f"{cfg.output.prefix}_graph.dat"
        executable_path = (
            step_directory("oslom-executable") / f"{cfg.output.prefix}_oslom_executable.txt"
        )
        assignments_path = (
            step_directory("membership") / f"{cfg.output.prefix}_oslom_assignments.json"
        )
        oslom_initialization_breadcrumb = (
            step_directory("oslom-initialization") / "oslom_initialization.complete"
        )
        leiden_hint_path = (
            step_directory("oslom-initialization") / f"{cfg.output.prefix}_leiden_hint.dat"
            if cfg.oslom.initialization == "leiden"
            else None
        )

        def run_directory(index: int):
            return step_directory(f"oslom-run-{index + 1:03d}")

        repetition_breadcrumbs = tuple(
            run_directory(i) / ".nro_complete" for i in range(cfg.oslom.repetitions)
        )
        strategy_outputs.extend(
            (
                graph_path,
                executable_path,
                assignments_path,
                oslom_initialization_breadcrumb,
                *((leiden_hint_path,) if leiden_hint_path is not None else ()),
                *repetition_breadcrumbs,
            )
        )

        def write_graph() -> None:
            write_oslom_graph(graph_path, load_adjacency(adjacency_path))

        runner.add_step(
            Step.python(
                name="Write OSLOM Graph",
                outputs=(graph_path,),
                inputs=(adjacency_path, network_validation_path),
                force=bool(cfg.output.overwrite),
                action=write_graph,
            )
        )

        def resolve_executable() -> None:
            executable = resolve_oslom_executable(cfg.oslom.executable)
            atomic_write_text(executable_path, str(executable) + "\n")

        runner.add_step(
            Step.python(
                name="Resolve OSLOM Executable",
                outputs=(executable_path,),
                force=bool(cfg.output.overwrite),
                action=resolve_executable,
                parameters={"executable": cfg.oslom.executable},
            )
        )
        hint_path: Path | None = cfg.oslom.initial_partition
        if cfg.oslom.initialization == "leiden":
            hint_path = leiden_hint_path
            assert hint_path is not None

            def write_initial_partition() -> None:
                write_hint(
                    hint_path,
                    leiden_partition(
                        load_adjacency(adjacency_path),
                        resolution=cfg.oslom.leiden_resolution,
                        iterations=cfg.oslom.leiden_iterations,
                        seed=cfg.oslom.leiden_seed,
                    ),
                )
                write_completion_breadcrumb(
                    oslom_initialization_breadcrumb,
                    "Network initialization complete\n",
                )

            runner.add_step(
                Step.python(
                    name="Resolve Network Initialization",
                    outputs=(hint_path, oslom_initialization_breadcrumb),
                    inputs=(graph_path, adjacency_path),
                    force=bool(cfg.output.overwrite),
                    action=write_initial_partition,
                    parameters={
                        "initialization": cfg.oslom.initialization,
                        "leiden_resolution": cfg.oslom.leiden_resolution,
                        "leiden_iterations": cfg.oslom.leiden_iterations,
                        "leiden_seed": cfg.oslom.leiden_seed,
                    },
                )
            )
        else:
            hint_path = None
            runner.add_step(
                Step.python(
                    name="Resolve Network Initialization",
                    outputs=(oslom_initialization_breadcrumb,),
                    inputs=(graph_path,),
                    force=bool(cfg.output.overwrite),
                    action=lambda: write_completion_breadcrumb(
                        oslom_initialization_breadcrumb,
                        "Network initialization complete\n",
                    ),
                )
            )

        for i in range(cfg.oslom.repetitions):
            repetition_name = f"OSLOM Repetition {i + 1}/{cfg.oslom.repetitions}"
            repetition_dir = run_directory(i)
            repetition_breadcrumb = repetition_dir / ".nro_complete"

            def execute_repetition(
                repetition_dir: Path = repetition_dir,
                hint_path: Path | None = hint_path,
            ) -> None:
                executable = Path(executable_path.read_text(encoding="utf-8").strip())
                oslom_cfg = replace(
                    cfg.oslom,
                    executable=executable,
                    initial_partition=hint_path,
                )
                run_oslom(graph_path, repetition_dir, oslom_cfg, runner=runner)

            def validate_repetition(
                repetition_dir: Path = repetition_dir,
            ) -> tuple[bool, str]:
                candidates = (
                    repetition_dir / "graph.dat_oslo_files" / "tp_without_singletons",
                    repetition_dir / "graph.dat_oslo_files" / "tp",
                )
                if any(path.is_file() and path.stat().st_size > 0 for path in candidates):
                    return True, "OSLOM repetition contains a nonempty partition output."
                return False, f"OSLOM repetition has no nonempty tp output: {repetition_dir}"

            runner.add_step(
                Step.directory_step(
                    name=repetition_name,
                    directory=repetition_dir,
                    breadcrumb=repetition_breadcrumb,
                    inputs=(
                        graph_path,
                        executable_path,
                        oslom_initialization_breadcrumb,
                        *((hint_path,) if hint_path is not None else ()),
                    ),
                    force=bool(cfg.output.overwrite),
                    action=execute_repetition,
                    validate=validate_repetition,
                    breadcrumb_text="OSLOM repetition complete\n",
                    parameters=config_payload["oslom"],
                )
            )

        def compute_consensus() -> None:
            with np.load(input_state_path, allow_pickle=False) as state:
                labels = np.asarray(state["labels"], dtype=np.int64)
                mask = np.asarray(state["mask"], dtype=bool)
                n_microparcels = int(state["n_microparcels"][0])
            runs: list[list[set[int]]] = []
            for index in range(cfg.oslom.repetitions):
                repetition_dir = run_directory(index)
                candidates = (
                    repetition_dir / "graph.dat_oslo_files" / "tp_without_singletons",
                    repetition_dir / "graph.dat_oslo_files" / "tp",
                )
                existing = next((path for path in candidates if path.is_file()), None)
                if existing is None:
                    raise RuntimeError(
                        f"Completed OSLOM repetition has no tp output: {repetition_dir}"
                    )
                runs.append(parse_tp(existing))
            stability, homeless, overlap, ref_idx = membership_stability(
                runs,
                n_microparcels,
                cfg.consensus.minimum_match_jaccard,
            )
            vertex_stability = np.zeros((len(labels), stability.shape[1]), dtype=np.float32)
            vertex_stability[mask] = stability[labels[mask]]
            vertex_homeless = np.ones(len(labels), dtype=np.float32)
            vertex_homeless[mask] = homeless[labels[mask]]
            vertex_overlap = np.zeros(len(labels), dtype=np.float32)
            vertex_overlap[mask] = overlap[labels[mask]]
            atomic_save_npz(
                network_state_path,
                compressed=True,
                vertex_stability=vertex_stability,
                vertex_homeless=vertex_homeless,
                vertex_overlap=vertex_overlap,
                ref_idx=np.asarray([ref_idx], dtype=np.int64),
            )
            atomic_write_text(
                assignments_path,
                json.dumps(
                    [[[int(vertex) for vertex in sorted(group)] for group in fit] for fit in runs]
                )
                + "\n",
            )

        runner.add_step(
            Step.python(
                name="Compute OSLOM Consensus",
                outputs=(network_state_path, assignments_path),
                inputs=tuple(repetition_breadcrumbs) + (input_state_path,),
                force=bool(cfg.output.overwrite),
                action=compute_consensus,
                parameters=config_payload["oslom"],
            )
        )

    private_outputs.extend(strategy_outputs)
    publication_inputs = (*source_inputs, *private_outputs)

    def compute_labels() -> None:
        with np.load(network_state_path, allow_pickle=False) as consensus:
            vertex_stability = np.asarray(consensus["vertex_stability"], dtype=np.float32)
        if cfg.labeling.enabled:
            references = project_references_to_cifti(
                spatial_reference_path,
                space=cfg.inputs.space,
                source_surfaces=cfg.inputs.source_surfaces,
                anatomical_reference=cfg.inputs.anatomical_reference,
                mni_to_t1w_transform=cfg.inputs.mni_to_t1w_transform,
                labeling_surfaces=cfg.inputs.labeling_surfaces,
                wb_command=cfg.inputs.wb_command,
                run_command=runner.run_child,
                work_directory=labeling_path.parent,
                identifiers=cfg.labeling.references,
            )
            records = rank_reference_candidates(
                vertex_stability.T,
                references,
                cfg.labeling.candidates_per_reference,
                cfg.labeling.assignment,
            )
        else:
            records = []
        atomic_write_text(
            labeling_path,
            json.dumps(
                {
                    "map_names": network_map_names(vertex_stability.shape[1], records),
                    "candidates": records,
                },
                indent=2,
            )
            + "\n",
        )

    runner.add_step(
        Step.python(
            name="Assign Heuristic Network Labels",
            outputs=(labeling_path,),
            inputs=tuple(
                dict.fromkeys(
                    (
                        network_state_path,
                        spatial_reference_path,
                        *cfg.inputs.source_surfaces,
                        *cfg.inputs.labeling_surfaces,
                        *(
                            (cfg.inputs.anatomical_reference,)
                            if cfg.inputs.anatomical_reference
                            else ()
                        ),
                        *(
                            (cfg.inputs.mni_to_t1w_transform,)
                            if cfg.inputs.mni_to_t1w_transform
                            else ()
                        ),
                        *labeling_inputs,
                    )
                )
            ),
            force=bool(cfg.output.overwrite),
            action=compute_labels,
            parameters={
                **config_payload["labeling"],
                "labeling_references": LABELING_REFERENCES_VERSION,
            },
        )
    )

    paths = fixed_output_paths(out, cfg.output.prefix)
    membership_path = paths["membership"]
    stability_path = paths["stability"]
    homeless_path = paths["homeless"]
    overlap_path = paths["overlap"]
    labels_tsv_path = paths["network_labels"]
    labels_json_path = paths["network_labels_metadata"]
    outputs: NetworkOutputs = {
        "membership": membership_path,
        "membership_metadata": paths["membership_metadata"],
        **(
            {
                "stability": stability_path,
                "stability_metadata": paths["stability_metadata"],
                "homeless": homeless_path,
                "homeless_metadata": paths["homeless_metadata"],
                "overlap": overlap_path,
                "overlap_metadata": paths["overlap_metadata"],
            }
            if cfg.parcellation_strategy == "oslom" and cfg.oslom.repetitions > 1
            else {}
        ),
        "network_labels": labels_tsv_path,
        "network_labels_metadata": labels_json_path,
    }

    def write_publication() -> None:
        with np.load(input_state_path, allow_pickle=False) as state:
            labels = np.asarray(state["labels"], dtype=np.int64)
            mask = np.asarray(state["mask"], dtype=bool)
            vertex_counts = tuple(int(value) for value in state["vertex_counts"])
            n_microparcels = int(state["n_microparcels"][0])
        with np.load(network_state_path, allow_pickle=False) as consensus:
            vertex_stability = np.asarray(consensus["vertex_stability"], dtype=np.float32)
            vertex_homeless = np.asarray(consensus["vertex_homeless"], dtype=np.float32)
            vertex_overlap = np.asarray(consensus["vertex_overlap"], dtype=np.float32)
            ref_idx = int(consensus["ref_idx"][0])
        network_validation = json.loads(network_validation_path.read_text(encoding="utf-8"))
        edge_value = network_validation["edge_count"]
        edge_count = int(edge_value) if edge_value is not None else None
        feature_reduction = (
            json.loads(feature_summary_path.read_text(encoding="utf-8"))
            if cfg.parcellation_strategy != "oslom"
            else None
        )
        labeling = json.loads(labeling_path.read_text(encoding="utf-8"))
        map_names = [str(value) for value in labeling["map_names"]]
        label_records = list(labeling["candidates"])
        n_vertices = len(labels)
        network_arrays = (
            [vertex_stability[:, index] for index in range(vertex_stability.shape[1])]
            if cfg.parcellation_strategy in {*ICA_STRATEGIES, "clustering"}
            else [
                (vertex_stability[:, index] > cfg.consensus.assignment_threshold).astype(np.float32)
                for index in range(vertex_stability.shape[1])
            ]
        )

        out.mkdir(parents=True, exist_ok=True)
        for old_path in out.iterdir():
            if not old_path.name.startswith(f"{cfg.output.prefix}_"):
                continue
            if old_path.is_file() or old_path.is_symlink():
                old_path.unlink()
        write_cifti_dense_scalar(membership_path, spatial_reference_path, network_arrays, map_names)
        candidate_by_network: dict[int, list[dict]] = {}
        for record in label_records:
            candidate_by_network.setdefault(int(record["network"]), []).append(record)
        indexed_networks = [
            {
                "Name": map_names[network - 1],
                "Network": network,
                "Labels": [
                    f"network{network:03d}",
                    *[str(record["candidate"]) for record in candidate_by_network.get(network, [])],
                ],
                "Candidates": candidate_by_network.get(network, []),
            }
            for network in range(1, len(network_arrays) + 1)
        ]
        common_index_metadata = {
            "Module": "networks",
            "Space": cfg.inputs.space,
            "SmoothingFWHMmm": cfg.inputs.smoothing_mm,
            "ConnectivitySource": cfg.connectivity_source,
            "SourceRepresentation": cfg.inputs.source_representation,
            "ParcellationStrategy": cfg.parcellation_strategy,
            "FeatureReduction": feature_reduction,
        }
        write_indexed_cifti_sidecar(
            membership_path,
            indexed_networks,
            lookup_fields=("Network", "Labels", "Name"),
            metadata={**common_index_metadata, "Statistic": "membership"},
        )
        if cfg.parcellation_strategy == "oslom" and cfg.oslom.repetitions > 1:
            write_cifti_dense_scalar(
                stability_path,
                spatial_reference_path,
                [vertex_stability[:, index] for index in range(vertex_stability.shape[1])],
                map_names,
            )
            write_indexed_cifti_sidecar(
                stability_path,
                indexed_networks,
                lookup_fields=("Network", "Labels", "Name"),
                metadata={**common_index_metadata, "Statistic": "stability"},
            )
            write_cifti_dense_scalar(
                homeless_path,
                spatial_reference_path,
                [
                    vertex_homeless,
                    (vertex_homeless > cfg.consensus.homeless_threshold).astype(np.float32),
                ],
                ["Homeless stability", "Homeless binary"],
            )
            write_indexed_cifti_sidecar(
                homeless_path,
                [
                    {"Name": "Homeless stability", "Measure": "homeless_stability"},
                    {"Name": "Homeless binary", "Measure": "homeless_binary"},
                ],
                lookup_fields=("Measure", "Name"),
                metadata={**common_index_metadata, "Statistic": "homelessness"},
            )
            write_cifti_dense_scalar(
                overlap_path,
                spatial_reference_path,
                [vertex_overlap],
                ["Overlap stability"],
            )
            write_indexed_cifti_sidecar(
                overlap_path,
                [{"Name": "Overlap stability", "Measure": "overlap_stability"}],
                lookup_fields=("Measure", "Name"),
                metadata={**common_index_metadata, "Statistic": "overlap"},
            )
        with labels_tsv_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=(
                    "reference",
                    "candidate",
                    "network",
                    "similarity_rank",
                    "similarity_score",
                ),
                delimiter="\t",
            )
            writer.writeheader()
            writer.writerows(label_records)
        label_metadata = {
            "method": (
                "one-to-one assignment by spatial correlation with population reference maps"
                if cfg.labeling.assignment == "one_to_one"
                else "independent spatial correlation with population reference maps"
            ),
            "assignment": cfg.labeling.assignment,
            "candidates_per_reference": cfg.labeling.candidates_per_reference,
            "references": list(cfg.labeling.references) if cfg.labeling.enabled else [],
            "reference_digests": reference_digests(cfg.labeling.references)
            if cfg.labeling.enabled
            else {},
            "labeling_references": LABELING_REFERENCES_VERSION,
            "map_names": map_names,
        }
        validate_network_label_metadata(label_metadata)
        atomic_write_text(
            labels_json_path,
            json.dumps(label_metadata, indent=2) + "\n",
        )
        publication_outputs = dict(outputs)
        manifest = {
            "domain": cfg.inputs.domain,
            "space": cfg.inputs.space,
            "smoothing_fwhm_mm": cfg.inputs.smoothing_mm,
            "n_spatial_nodes": n_vertices,
            "n_surface_vertices": n_vertices if cfg.inputs.domain == "surface" else None,
            "hemisphere_vertex_counts": list(vertex_counts)
            if cfg.inputs.domain == "surface"
            else [],
            "n_active_vertices": int(mask.sum()) if cfg.inputs.domain == "surface" else None,
            "n_gray_matter_voxels": n_vertices if cfg.inputs.domain == "volume" else None,
            "connectivity_source": cfg.connectivity_source,
            "source_representation": cfg.inputs.source_representation,
            "source_manifest": str(cfg.inputs.source_manifest),
            "source_features": str(cfg.inputs.features),
            "feature_reduction": feature_reduction,
            "n_source_locations": int(network_validation["source_locations"]),
            "n_microparcels": n_microparcels if n_microparcels >= 0 else None,
            "n_edges": edge_count,
            "parcellation_strategy": cfg.parcellation_strategy,
            "reference_run": (ref_idx + 1 if cfg.parcellation_strategy == "oslom" else None),
            "n_reference_networks": vertex_stability.shape[1],
            "source_surfaces": [str(path) for path in cfg.inputs.source_surfaces],
            "anatomical_labeling_provenance": (
                {
                    "manifest": str(cfg.inputs.anatomical_manifest),
                    "reference": str(cfg.inputs.anatomical_reference),
                    "mni_to_t1w_transform": str(cfg.inputs.mni_to_t1w_transform),
                }
                if cfg.labeling.enabled and cfg.inputs.space in {"T1w", "fsnative"}
                else None
            ),
            "outputs": {name: manifest_value(path) for name, path in publication_outputs.items()},
            "config": asdict(cfg),
            "configuration_fingerprint": selected_configuration_fingerprint(),
            "interpretation": (
                "ICA maps are sign-oriented positive loadings normalized to [0, 1]. "
                "These pseudo-probability display weights are not posterior probabilities."
                if cfg.parcellation_strategy == "ica"
                else "ICA correlation maps are unscaled Pearson correlations, in [-1, 1], "
                "between each location and a sign-oriented ICA component time course. "
                "Negative values mark anticorrelation."
                if cfg.parcellation_strategy == "ica_correlation"
                else (
                    "Clustering maps are min-max-normalized frequencies of assignment "
                    "across aligned mini-batch k-means fits."
                    if cfg.parcellation_strategy == "clustering"
                    else (
                        "Network stability values are repeated-fit assignment frequencies, "
                        "not posterior probabilities."
                        if cfg.oslom.repetitions > 1
                        else "Single-repetition OSLOM fit: stability, homeless, and overlap "
                        "metrics were not written."
                    )
                )
            ),
            "output_metadata_contract": networks_output_contract(),
        }
        validate_network_manifest(manifest)
        atomic_write_text(
            manifest_path,
            yaml.safe_dump(
                portable_public_payload(
                    manifest_path,
                    json.loads(json.dumps(manifest, default=json_path_default)),
                ),
                sort_keys=False,
            ),
        )

    def validate_publication() -> tuple[bool, str]:
        try:
            manifest = resolve_public_payload(
                manifest_path, yaml.safe_load(manifest_path.read_text()) or {}
            )
            validate_network_manifest(manifest)
            label_metadata = json.loads(labels_json_path.read_text(encoding="utf-8"))
            validate_network_label_metadata(label_metadata)
            for name, output in (manifest.get("outputs") or {}).items():
                if name in {"membership", "stability", "homeless", "overlap"}:
                    validate_indexed_cifti_sidecar(Path(output))
        except (OSError, yaml.YAMLError, TypeError, ValueError, KeyError):
            return False, f"Networks publication manifest is unreadable: {manifest_path}"
        valid, reason, _recorded_outputs = validate_recorded_publication(
            manifest,
            check_completion_time=publication_breadcrumb.is_file(),
        )
        if valid:
            current_config = json.loads(json.dumps(asdict(cfg), default=json_path_default))
            if scientific_values("networks", manifest.get("config", {})) != scientific_values(
                "networks", current_config
            ):
                return (
                    False,
                    "Published networks configuration differs from the requested workflow.",
                )
            current_fingerprint = selected_configuration_fingerprint()
            if (
                current_fingerprint is not None
                and manifest.get("configuration_fingerprint") != current_fingerprint
            ):
                return False, "Published networks configuration fingerprint is stale."
        return valid, reason

    runner.add_step(
        Step.directory_step(
            name="Publish Networks Directory",
            directory=out,
            breadcrumb=publication_breadcrumb,
            outputs=(manifest_path,),
            inputs=publication_inputs,
            force=bool(cfg.output.overwrite),
            action=write_publication,
            validate=validate_publication,
            breadcrumb_text="Networks directory publication complete\n",
            reset_directory=False,
            completion_boundary=completion_boundary,
            parameters={
                "parcellation_strategy": cfg.parcellation_strategy,
                **(
                    {"consensus": config_payload["consensus"]}
                    if cfg.parcellation_strategy == "oslom"
                    else {}
                ),
            },
        )
    )
    outputs["manifest"] = manifest_path
    return outputs


def run(
    cfg: ModuleConfig,
    *,
    runner: Runner | None = None,
) -> NetworkOutputs:
    """Construct the module graph, execute it through the shared runner, and return its outputs.

    Freshness is evaluated after graph construction. Processing and validation
    errors propagate to the caller; partial private outputs can support resumption.
    """
    runner_started = time.perf_counter()
    active_runner = runner or Runner(
        module_name="Networks Module",
        container=None,
        binds=(),
        logger=LOG,
    )
    outputs = build_module(cfg, active_runner)
    active_runner.execute_graph(started_at=runner_started)
    return outputs
