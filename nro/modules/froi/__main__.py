"""Measure one participant's fROIs, or summarize them across a project's participants."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from nro.definitions.runtime import load_runtime_configuration
from nro.engine.paths import module_derivatives_root
from nro.engine.targets import (
    DEFAULT_SMOOTHING_MM,
    DEFAULT_SPACE,
    is_fsaverage_space,
    is_surface_space,
)
from nro.modules.contrasts.contract import completion_manifest_path
from nro.modules.networks.contract import network_output_paths
from nro.orchestration.execution_context import ExecutionContext
from nro.orchestration.runtime import select_runtime_config
from nro.site.paths import bids_path

from .compute import Inputs
from .contract import dataset_prefix, froi_label, subject_output_paths, subject_prefix
from .definitions import load_definition, sources, validate_definition
from .module import build_module, dataset_step, subject_step


def build_parser() -> argparse.ArgumentParser:
    """Return the parser used by orchestration workers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--participant", help="BIDS participant ID; omit with --dataset")
    parser.add_argument("-P", "--project", required=True)
    parser.add_argument("-s", "--space", default=DEFAULT_SPACE)
    parser.add_argument("-S", "--smoothing", type=int, default=DEFAULT_SMOOTHING_MM)
    parser.add_argument("-w", "--workflow", default="main")
    parser.add_argument("--froi", required=True, metavar="ANALYSIS/VARIANT")
    parser.add_argument("--definition", help=argparse.SUPPRESS)
    parser.add_argument("--dataset", action="store_true", help="Run the node-dataset summary")
    parser.add_argument("--participants", nargs="*", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR")
    )
    return parser


def _gray_matter(project: str, participant: str, anat_id: str, space: str, bids_root, context):
    """Return the gray-matter mask for a volume space, or None for surfaces."""
    if is_surface_space(space):
        return None
    from nro.engine.gray_matter import infer_gray_matter_mask
    from nro.engine.templates import find_mni_gray_matter_mask

    if space.startswith("MNI"):

        def template_mask(layout) -> Path:
            # The TemplateFlow lookup reads only a reference grid's shape and affine.
            import tempfile

            import nibabel as nib
            import numpy as np

            with tempfile.TemporaryDirectory(prefix="froi-grid-") as directory:
                reference = Path(directory) / "grid.nii.gz"
                nib.save(
                    nib.Nifti1Image(np.zeros(layout.shape, np.uint8), np.asarray(layout.affine)),
                    reference,
                )
                return find_mni_gray_matter_mask(space=space, functional=reference)

        return template_mask
    return infer_gray_matter_mask(
        (),
        None,
        project=project,
        participant=participant,
        anat_directory=anat_id,
        space=space,
        execution_context=context,
    )


def _parcel_projector(project: str, participant: str, anat_id: str, space: str, bids_root, context):
    """Return a function that projects a packaged parcel set onto a layout of ``space``."""

    def project_parcels(name: str, layout):
        from nro.engine.io import read_public_json
        from nro.engine.parcels import parcel_images, project_parcels
        from nro.engine.paths import anatomical_manifest_path
        from nro.engine.surface_geometry import anatomical_surface_paths
        from nro.engine.templates import find_fsaverage_surface
        from nro.site.configuration import settings

        images = parcel_images(name, Path(settings()[0]["templates"]))
        native = space in {"T1w", "fsnative"}
        reference = transform = None
        if native:
            manifest_path = anatomical_manifest_path(
                f"sub-{participant}", project=project, anat_id=anat_id, bids_root=bids_root
            )
            if context is not None:
                manifest_path = context.input_path(manifest_path)
            outputs = read_public_json(manifest_path).get("outputs") or {}
            reference = outputs.get("brain_image")
            transform = (outputs.get("xfms") or {}).get("mni_to_t1w")
            if not reference or not transform:
                raise ValueError(
                    "Native parcels need outputs.brain_image and outputs.xfms.mni_to_t1w: "
                    f"{manifest_path}"
                )
            reference, transform = Path(reference), Path(transform)
            if context is not None:
                reference, transform = context.input_path(reference), context.input_path(transform)
        if layout.domain == "volume":
            return project_parcels(
                images,
                shape=layout.shape,
                affine=layout.affine,
                anatomical_reference=reference,
                mni_to_t1w_transform=transform,
            )
        if space == "fsnative":
            surfaces = anatomical_surface_paths(
                manifest_path.parent, participant, "midthickness", space
            )
        else:
            surfaces = tuple(
                find_fsaverage_surface(hemi=hemi, surface="midthickness", n_vertices=count)
                for hemi, count in zip(("L", "R"), layout.counts, strict=True)
            )
        return project_parcels(
            images,
            surfaces=tuple(surfaces),
            anatomical_reference=reference,
            mni_to_t1w_transform=transform,
        )

    return project_parcels


def main(
    argv: list[str] | None = None, *, execution_context: ExecutionContext | None = None
) -> None:
    """Resolve the workflow snapshot and run one participant or dataset fROI work item."""
    args = build_parser().parse_args(argv)
    if execution_context is not None and execution_context.project != args.project:
        raise ValueError("fROI project differs from its execution context")
    if args.dataset == bool(args.participant):
        raise SystemExit("Give exactly one of --participant and --dataset")
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(message)s")
    runtime = select_runtime_config(
        project=args.project,
        workflow_id=args.workflow,
        configuration_class="froi",
        execution_context=execution_context,
    )
    config_id, config = load_runtime_configuration(runtime, "froi")
    definition = (
        validate_definition(json.loads(args.definition))
        if args.definition
        else load_definition(args.froi)
    )
    bids_root = Path(bids_path() if execution_context is None else execution_context.paths.bids)
    project_root = bids_root / args.project
    resolve = Path if execution_context is None else execution_context.input_path
    base = module_derivatives_root("froi", config_id, project=args.project, bids_root=bids_root)
    if args.dataset:
        participants = [p.removeprefix("sub-") for p in (args.participants or [])]
        manifests = {
            participant: resolve(
                subject_output_paths(
                    base / f"sub-{participant}" / f"froi-{froi_label(args.froi)}",
                    subject_prefix(participant, args.froi, args.space, args.smoothing),
                )["manifest"]
            )
            for participant in participants
        }
        step, _ = dataset_step(
            identifier=args.froi,
            definition=definition,
            participants=participants,
            space=args.space,
            smoothing=args.smoothing,
            subject_manifests=manifests,
            output_root=base / f"froi-{froi_label(args.froi)}" / "node-dataset",
            prefix=dataset_prefix(args.froi, args.space, args.smoothing),
            overwrite=args.overwrite,
            execution_context=execution_context,
        )
        build_module(step, execution_context=execution_context).execute_graph()
        return
    participant = args.participant.removeprefix("sub-")
    inputs = Inputs(resolve=resolve)
    for source in sources(definition):
        if source.module == "contrasts":
            inputs.contrasts[source.model] = resolve(
                completion_manifest_path(
                    project_root,
                    str(config["contrasts_directory"]),
                    participant,
                    source.model,
                    args.space,
                    args.smoothing,
                )
            )
        else:
            inputs.networks = resolve(
                network_output_paths(
                    module_derivatives_root(
                        "networks",
                        str(config["networks_directory"]),
                        project=args.project,
                        bids_root=bids_root,
                    )
                    / f"sub-{participant}",
                    participant,
                    args.space,
                    args.smoothing,
                )["membership"]
            )
    if is_fsaverage_space(args.space):
        from nro.engine.templates import fsaverage_cortex_mask

        inputs.cortex = fsaverage_cortex_mask(args.space)
    inputs.gray_matter = _gray_matter(
        args.project,
        participant,
        str(config["anat_directory"]),
        args.space,
        bids_root,
        execution_context,
    )
    if definition["parcels"]:
        inputs.parcels = _parcel_projector(
            args.project,
            participant,
            str(config["anat_directory"]),
            args.space,
            bids_root,
            execution_context,
        )
    step, _ = subject_step(
        identifier=args.froi,
        definition=definition,
        participant=participant,
        space=args.space,
        smoothing=args.smoothing,
        inputs=inputs,
        output_root=base / f"sub-{participant}" / f"froi-{froi_label(args.froi)}",
        prefix=subject_prefix(participant, args.froi, args.space, args.smoothing),
        block_size=int(config["spatial_block_size"]),
        overwrite=args.overwrite,
        execution_context=execution_context,
    )
    build_module(step, execution_context=execution_context).execute_graph()


if __name__ == "__main__":
    main()
