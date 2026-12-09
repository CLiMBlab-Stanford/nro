"""Parse command-line arguments and run one functional work item."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Optional, Sequence

from nro.definitions.runtime import SETTINGS
from nro.engine.container import (
    ContainerSettings,
    add_container_arguments,
    build_container,
)
from nro.engine.image_paths import nifti_stem
from nro.engine.paths import (
    func_session_dir,
    func_subject_dir,
    is_bids_session_id,
    module_work_root,
    resolve_cwd_path,
    resolve_project_path,
    resolve_project_work_path,
    work_item_work_dir,
)
from nro.engine.targets import supported_output_spaces
from nro.modules.func.resolver import (
    ResolvedFuncRun,
    resolve_func_run_request,
)
from nro.orchestration.execution_context import ExecutionContext
from nro.site.configuration import settings as site_settings

from . import module as graph_module
from .config import Inputs, Options, normalize_output_spaces
from .module import run

LOG = logging.getLogger("func")


def _build_argparser() -> argparse.ArgumentParser:
    cfg = SETTINGS.func
    p = argparse.ArgumentParser(
        prog="nro.modules.func",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=graph_module.__doc__,
    )
    p.add_argument("--sbref", type=Path)
    p.add_argument("--epi", type=Path)
    p.add_argument("--se1", type=Path)
    p.add_argument("--se2", type=Path)
    p.add_argument("--se1-json", type=Path)
    p.add_argument("--se2-json", type=Path)
    p.add_argument("--epi-json", type=Path)
    p.add_argument("--sbref-json", type=Path)
    p.add_argument(
        "--run-stem",
        type=str,
        default=None,
        help="Minimal-mode BIDS run identifier, e.g. sub-c001_ses-ex123_task-langloc_run-01",
    )
    p.add_argument(
        "--sdc-from-sbref-pair",
        action="store_true",
        default=bool(cfg.sdc_from_sbref_pair),
        help="In minimal mode, resolve the topup pair from opposite-PE SBRefs instead of fmap/ SE fieldmaps.",
    )

    p.add_argument("--bbregister-surf", choices=["white", "pial"], default=cfg.bbregister_surf)
    p.add_argument(
        "--bbregister-init", choices=["coreg", "fsl", "header", "rr"], default=cfg.bbregister_init
    )
    p.add_argument("--bbregister-dof", type=int, choices=[6, 9, 12], default=cfg.bbregister_dof)
    p.add_argument("--output-grid", choices=["t1_native", "t1_epi_vox"], default=cfg.output_grid)

    p.add_argument(
        "--sdc-method",
        choices=["syn", "synbold_disco"],
        default=str(cfg.sdc_method),
        help=(
            "Fieldmapless SDC fallback. Reverse-PE fieldmaps, when available, "
            "instead use TOPUP, readout-aware field transfer, SBRef PE refinement, "
            "and BBR."
        ),
    )
    p.add_argument("--synbold-disco-image", type=Path, default=Path(cfg.synbold_disco_image))
    p.add_argument("--synbold-disco-license", type=Path, default=Path(cfg.synbold_disco_license))
    p.add_argument(
        "--synbold-overlap-erosion-voxels",
        type=int,
        default=int(cfg.synbold_overlap_erosion_voxels),
    )
    p.add_argument(
        "--synbold-min-overlap-voxels", type=int, default=int(cfg.synbold_min_overlap_voxels)
    )
    p.add_argument(
        "--synbold-max-rigid-translation-mm",
        type=float,
        default=float(cfg.synbold_max_rigid_translation_mm),
    )
    p.add_argument(
        "--synbold-max-rigid-rotation-degrees",
        type=float,
        default=float(cfg.synbold_max_rigid_rotation_degrees),
    )
    p.add_argument(
        "--sbref-max-rigid-displacement-mm",
        type=float,
        default=float(cfg.sbref_max_rigid_displacement_mm),
    )
    p.add_argument(
        "--sbref-max-rigid-rotation-degrees",
        type=float,
        default=float(cfg.sbref_max_rigid_rotation_degrees),
    )
    p.add_argument(
        "--sbref-min-support-overlap", type=float, default=float(cfg.sbref_min_support_overlap)
    )
    p.add_argument(
        "--sbref-min-intensity-correlation",
        type=float,
        default=float(cfg.sbref_min_intensity_correlation),
    )
    p.add_argument("--topup-config", type=str, default=cfg.topup_config)
    p.add_argument("--ica-aroma-cmd", type=Path, default=cfg.ica_aroma_cmd)
    p.add_argument(
        "--ica-classifier",
        choices=["none", "ica_aroma", "cicada"],
        default=cfg.ica_classifier,
    )
    p.add_argument(
        "--ica-regression",
        choices=["aggressive", "nonaggressive"],
        default=cfg.ica_regression,
    )
    p.add_argument("--cicada-tolerance", type=int, default=int(cfg.cicada_tolerance))
    p.add_argument(
        "--cicada-smoothing-retention-mode",
        choices=["revised", "historical"],
        default=cfg.cicada_smoothing_retention_mode,
    )
    p.add_argument(
        "--use-jacobian",
        action="store_true",
        default=cfg.use_jacobian,
        help=(
            "Experimentally Jacobian-modulate the corrected registration reference. "
            "Disabled by default; this does not modulate the final BOLD timeseries."
        ),
    )
    p.add_argument(
        "--fieldmap-syn-refine",
        action=argparse.BooleanOptionalAction,
        default=bool(cfg.fieldmap_syn_refine),
        help=(
            "Experimentally apply unrestricted anatomical SyN after reverse-PE "
            "fieldmap correction, SBRef PE refinement, and BBR. Disabled by default."
        ),
    )
    p.add_argument("--syn-base-transform", type=str, default=str(cfg.syn_base_transform))
    p.add_argument("--syn-base-convergence", type=str, default=str(cfg.syn_base_convergence))
    p.add_argument("--syn-base-shrink-factors", type=str, default=str(cfg.syn_base_shrink_factors))
    p.add_argument(
        "--syn-base-smoothing-sigmas", type=str, default=str(cfg.syn_base_smoothing_sigmas)
    )
    p.add_argument("--syn-refine-transform", type=str, default=str(cfg.syn_refine_transform))
    p.add_argument("--syn-refine-convergence", type=str, default=str(cfg.syn_refine_convergence))
    p.add_argument(
        "--syn-refine-shrink-factors", type=str, default=str(cfg.syn_refine_shrink_factors)
    )
    p.add_argument(
        "--syn-refine-smoothing-sigmas", type=str, default=str(cfg.syn_refine_smoothing_sigmas)
    )
    p.add_argument(
        "--marss-mode",
        choices=["off", "diagnose", "auto"],
        default=cfg.marss_mode,
        help="Diagnose or correct the native simultaneous-slice artifact before resampling.",
    )
    p.add_argument(
        "--marss-min-multiband-factor",
        type=int,
        default=int(cfg.marss_min_multiband_factor),
        help="Minimum multiband factor corrected by MARSS auto mode.",
    )
    p.add_argument(
        "--gradient-unwarping",
        choices=["auto", "off"],
        default=cfg.gradient_unwarping,
        help="Apply a matching site hardware profile, or disable gradient unwarping.",
    )

    p.add_argument(
        "--project",
        default=SETTINGS.common.project,
        help="BIDS project name under the configured top-level data directory.",
    )
    p.add_argument(
        "--func-id",
        default=SETTINGS.common.func_id,
        help="Functional module configuration ID.",
    )
    p.add_argument(
        "--anat-id",
        default=SETTINGS.common.anat_id,
        help="Anatomical module configuration ID.",
    )
    p.add_argument("--fsaverage-template", default=cfg.fsaverage_template)
    p.add_argument("--sub-id", required=True, help="Subject identifier, e.g. sub-c001")
    p.add_argument("--ses-id", default=None, help="Optional session identifier, e.g. ses-ex31524")
    p.add_argument("--work-dir", type=Path, default=cfg.work_dir)

    p.add_argument(
        "--debug-first-nvols",
        type=int,
        default=cfg.debug_first_nvols,
        help="If >0, run on only the first N volumes of the EPI (faster debug runs).",
    )
    p.add_argument(
        "--io-chunk-vols",
        type=int,
        default=int(cfg.io_chunk_vols),
        help="Number of volumes to read at a time for chunked nibabel-based I/O operations.",
    )
    p.add_argument("--overwrite", action="store_true", default=cfg.overwrite)
    p.add_argument(
        "--output-spaces",
        nargs="+",
        default=list(supported_output_spaces(str(cfg.fsaverage_template))),
        help="Supported output spaces to generate.",
    )
    p.add_argument("--verbose", action="store_true", default=cfg.verbose)

    add_container_arguments(p, cfg.container)
    return p


def main(
    argv: Optional[Sequence[str]] = None, *, execution_context: ExecutionContext | None = None
) -> None:
    """Parse CLI arguments and run the functional module."""
    args = _build_argparser().parse_args(argv)
    if int(args.marss_min_multiband_factor) < 2:
        raise SystemExit("--marss-min-multiband-factor must be at least 2")
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    project = str(args.project)
    explicit_mode = args.epi is not None or args.epi_json is not None
    minimal_mode = bool(str(args.run_stem or "").strip())
    if explicit_mode and minimal_mode:
        raise SystemExit(
            "Use either explicit input paths (--epi/--epi-json/...) or minimal mode (--run-stem), not both."
        )
    if (not explicit_mode) and (not minimal_mode):
        raise SystemExit(
            "Either explicit input paths (--epi and --epi-json) or minimal mode (--run-stem) is required."
        )

    for key in (
        "sbref",
        "epi",
        "se1",
        "se2",
        "se1_json",
        "se2_json",
        "epi_json",
        "sbref_json",
    ):
        setattr(args, key, resolve_project_path(getattr(args, key), project=project))
    args.ica_aroma_cmd = resolve_cwd_path(args.ica_aroma_cmd)
    args.synbold_disco_image = resolve_cwd_path(args.synbold_disco_image)
    args.synbold_disco_license = resolve_cwd_path(args.synbold_disco_license)

    ses_id = str(args.ses_id).strip() if args.ses_id is not None else None
    if ses_id == "":
        ses_id = None
    if ses_id is not None and (not is_bids_session_id(ses_id)):
        raise SystemExit(f"--ses-id must look like a BIDS session ID (ses-*), got {ses_id!r}")

    resolved: Optional[ResolvedFuncRun] = None
    if minimal_mode:
        resolved = resolve_func_run_request(
            project=project,
            sub_id=str(args.sub_id),
            ses_id=ses_id,
            run_stem=str(args.run_stem).strip(),
            sdc_from_sbref_pair=bool(args.sdc_from_sbref_pair),
        )
        args.epi = resolved.bold.img
        args.epi_json = resolved.bold.metadata_path
        args.sbref = resolved.sbref.img if resolved.sbref is not None else None
        args.sbref_json = resolved.sbref.metadata_path if resolved.sbref is not None else None
        args.se1 = resolved.pair.se1.img if resolved.pair is not None else None
        args.se2 = resolved.pair.se2.img if resolved.pair is not None else None
        args.se1_json = resolved.pair.se1.metadata_path if resolved.pair is not None else None
        args.se2_json = resolved.pair.se2.metadata_path if resolved.pair is not None else None
        if resolved.selection_warning:
            LOG.info(
                "Resolved %s -> %s (%s)",
                resolved.requested_run_stem,
                resolved.resolved_run_stem,
                resolved.selection_warning,
            )
        else:
            LOG.info("Resolved %s -> %s", resolved.requested_run_stem, resolved.resolved_run_stem)
    else:
        if args.epi is None or args.epi_json is None:
            raise SystemExit("Explicit mode requires both --epi and --epi-json.")
        if (args.se1 is None) != (args.se1_json is None):
            raise SystemExit("--se1 and --se1-json must be provided together.")
        if (args.se2 is None) != (args.se2_json is None):
            raise SystemExit("--se2 and --se2-json must be provided together.")
        if (args.sbref is None) != (args.sbref_json is None):
            raise SystemExit("--sbref and --sbref-json must be provided together.")

    if ses_id is None:
        out_dir = func_subject_dir(str(args.sub_id), project=project, func_id=str(args.func_id))
    else:
        out_dir = func_session_dir(
            str(args.sub_id), ses_id, project=project, func_id=str(args.func_id)
        )
    work_dir: Path = resolve_project_work_path(
        args.work_dir
        or work_item_work_dir(
            "func",
            module_work_root("func", str(args.func_id), project=project),
            sub_id=str(args.sub_id),
            ses_id=ses_id,
            run_stem=nifti_stem(Path(args.epi)),
        ),
        project=project,
    )
    epi_metadata = None
    epi_metadata_sources: tuple[Path, ...] = ()
    sbref_metadata = None
    sbref_metadata_sources: tuple[Path, ...] = ()
    se1_metadata = None
    se1_metadata_sources: tuple[Path, ...] = ()
    se2_metadata = None
    se2_metadata_sources: tuple[Path, ...] = ()
    sbref_metadata_inheritance = None
    if resolved is not None:
        epi_metadata = dict(resolved.bold.metadata)
        epi_metadata_sources = resolved.bold.metadata_sources
        if resolved.sbref is not None:
            sbref_metadata = dict(resolved.sbref.metadata)
            sbref_metadata_sources = resolved.sbref.metadata_sources
        if resolved.pair is not None:
            se1_metadata = dict(resolved.pair.se1.metadata)
            se1_metadata_sources = resolved.pair.se1.metadata_sources
            se2_metadata = dict(resolved.pair.se2.metadata)
            se2_metadata_sources = resolved.pair.se2.metadata_sources
        if resolved.sbref is not None and resolved.sbref.metadata_inheritance is not None:
            sbref_metadata_inheritance = dict(resolved.sbref.metadata_inheritance)
            LOG.info(
                "Using SBRef %s with metadata inherited from exact-run BOLD metadata %s.",
                resolved.sbref.img,
                ", ".join(str(path) for path in resolved.bold.metadata_sources),
            )

    container = build_container(
        ContainerSettings.from_args(args),
        work_directory=work_dir,
        execution_context=execution_context,
    )
    site, _ = site_settings()

    inputs = Inputs(
        sbref=args.sbref,
        epi=args.epi,
        se1=args.se1,
        se2=args.se2,
        se1_json=args.se1_json,
        se2_json=args.se2_json,
        epi_json=args.epi_json,
        sbref_json=args.sbref_json,
        epi_metadata=epi_metadata,
        epi_metadata_sources=epi_metadata_sources,
        sbref_metadata=sbref_metadata,
        sbref_metadata_sources=sbref_metadata_sources,
        se1_metadata=se1_metadata,
        se1_metadata_sources=se1_metadata_sources,
        se2_metadata=se2_metadata,
        se2_metadata_sources=se2_metadata_sources,
        sbref_metadata_inheritance=sbref_metadata_inheritance,
    )

    opts = Options(
        out_dir=out_dir,
        work_dir=work_dir,
        project=project,
        func_id=str(args.func_id),
        anat_id=str(args.anat_id),
        sub_id=str(args.sub_id),
        ses_id=ses_id,
        overwrite=bool(args.overwrite),
        output_grid=str(args.output_grid),
        topup_config=str(args.topup_config),
        ica_aroma_cmd=(Path(args.ica_aroma_cmd) if args.ica_aroma_cmd is not None else None),
        ica_classifier=str(args.ica_classifier),
        ica_regression=str(args.ica_regression),
        cicada_tolerance=int(args.cicada_tolerance),
        cicada_smoothing_retention_mode=str(args.cicada_smoothing_retention_mode),
        use_jacobian=bool(args.use_jacobian),
        fieldmap_syn_refine=bool(args.fieldmap_syn_refine),
        syn_base_transform=str(args.syn_base_transform),
        syn_base_convergence=str(args.syn_base_convergence),
        syn_base_shrink_factors=str(args.syn_base_shrink_factors),
        syn_base_smoothing_sigmas=str(args.syn_base_smoothing_sigmas),
        syn_refine_transform=str(args.syn_refine_transform),
        syn_refine_convergence=str(args.syn_refine_convergence),
        syn_refine_shrink_factors=str(args.syn_refine_shrink_factors),
        syn_refine_smoothing_sigmas=str(args.syn_refine_smoothing_sigmas),
        marss_mode=str(args.marss_mode),
        marss_min_multiband_factor=int(args.marss_min_multiband_factor),
        gradient_unwarping=str(args.gradient_unwarping),
        gradient_unwarp_image=Path(site["gradient_unwarp"]),
        gradient_unwarp_runtime=str(site["runtime"]),
        fsaverage_template=str(args.fsaverage_template),
        bbregister_surf=str(args.bbregister_surf),
        bbregister_init=str(args.bbregister_init),
        bbregister_dof=int(args.bbregister_dof),
        container=container,
        debug_first_nvols=int(args.debug_first_nvols),
        output_spaces=normalize_output_spaces(args.output_spaces),
        io_chunk_vols=max(1, int(args.io_chunk_vols)),
        sdc_method=str(args.sdc_method),
        synbold_disco_image=Path(args.synbold_disco_image),
        synbold_disco_license=Path(args.synbold_disco_license),
        synbold_disco_engine=str(args.container_engine),
        synbold_overlap_erosion_voxels=max(0, int(args.synbold_overlap_erosion_voxels)),
        synbold_min_overlap_voxels=max(1, int(args.synbold_min_overlap_voxels)),
        synbold_max_rigid_translation_mm=float(args.synbold_max_rigid_translation_mm),
        synbold_max_rigid_rotation_degrees=float(args.synbold_max_rigid_rotation_degrees),
        sbref_max_rigid_displacement_mm=float(args.sbref_max_rigid_displacement_mm),
        sbref_max_rigid_rotation_degrees=float(args.sbref_max_rigid_rotation_degrees),
        sbref_min_support_overlap=float(args.sbref_min_support_overlap),
        sbref_min_intensity_correlation=float(args.sbref_min_intensity_correlation),
    )

    run(inputs, opts, execution_context=execution_context)
