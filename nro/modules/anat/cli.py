"""Parse command-line arguments and run one anatomical work item."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Optional, Sequence

from nro.definitions.markup import active_source_markup
from nro.definitions.runtime import SETTINGS
from nro.engine.container import (
    ContainerSettings,
    add_container_arguments,
    build_container,
)
from nro.engine.io import (
    require_nonempty_file,
)
from nro.engine.paths import (
    anat_subject_dir,
    module_derivatives_root,
    module_work_root,
    resolve_project_path,
    resolve_project_work_path,
    work_item_work_dir,
)
from nro.modules.anat.inputs import (
    load_anat_image,
)
from nro.orchestration.execution_context import ExecutionContext
from nro.site.configuration import settings as site_settings

from .module import Inputs, Options, run
from .msmall import resolve_msmall_calibration

LOG = logging.getLogger("anat")


def _build_argparser() -> argparse.ArgumentParser:
    cfg = SETTINGS.anat
    p = argparse.ArgumentParser(prog="nro.modules.anat")
    p.add_argument("--project", default=SETTINGS.common.project)
    p.add_argument("--anat-id", default=SETTINGS.common.anat_id)
    p.add_argument("--sub-id", required=True)
    p.add_argument("--fs-subject", default=cfg.fs_subject)
    p.add_argument("--fsaverage-template", default=cfg.fsaverage_template)
    p.add_argument("--t1w", action="append", default=[], type=Path)
    p.add_argument("--t2w", action="append", default=[], type=Path)
    p.add_argument(
        "--selection-strategy", choices=["first", "robust_average"], default=cfg.selection_strategy
    )
    p.add_argument(
        "--t1w-fallback",
        choices=["synthesize_from_t2w", "skip"],
        default=cfg.t1w_fallback,
    )
    p.add_argument(
        "--surface-reconstruction-engine",
        choices=["freesurfer", "fastsurfer"],
        default=cfg.surface_reconstruction_engine,
    )
    p.add_argument(
        "--gradient-unwarping",
        choices=["auto", "off"],
        default=cfg.gradient_unwarping,
    )
    p.add_argument("--mni-template", type=Path, default=cfg.mni_template)
    p.add_argument("--synthstrip-container", type=Path, default=cfg.synthstrip_container)
    p.add_argument("--freesurfer-container", type=Path, default=cfg.freesurfer_container)
    p.add_argument("--fastsurfer-container", type=Path, default=cfg.fastsurfer_container)
    p.add_argument("--lesion", action="store_true")
    p.add_argument("--lesion-masker-command", type=Path, default=cfg.lesion.masker_command)
    p.add_argument("--freesurfer-subjects-dir", type=Path, default=cfg.freesurfer_subjects_dir)
    p.add_argument("--out-dir", type=Path, default=cfg.out_dir)
    p.add_argument("--work-dir", type=Path, default=cfg.work_dir)
    p.add_argument("--overwrite", action="store_true", default=cfg.overwrite)
    p.add_argument("--verbose", action="store_true", default=cfg.verbose)
    add_container_arguments(p, cfg.container)
    return p


def source_image_path(path: Path, *, project: str) -> Path:
    """Resolve a source image's directory while keeping its BIDS file name.

    git-annex stores each image as a symlink to an object whose name lacks the
    BIDS suffix, so resolving the file itself would lose the modality.
    """
    return resolve_project_path(path.parent, project=project) / path.name


def main(
    argv: Optional[Sequence[str]] = None, *, execution_context: ExecutionContext | None = None
) -> None:
    """Parse and execute one anatomical module work item."""
    args = _build_argparser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    project = str(args.project)
    t1w = [load_anat_image(source_image_path(path, project=project)) for path in args.t1w]
    t2w = [load_anat_image(source_image_path(path, project=project)) for path in args.t2w]
    markup = active_source_markup(project=project)
    msmall = (
        resolve_msmall_calibration(
            markup=markup,
            t1w=[image.image for image in t1w],
            t2w=[image.image for image in t2w],
            parameters=SETTINGS.anat.msmall.as_dict(),
            surface_engine=str(args.surface_reconstruction_engine),
            selection_strategy=str(args.selection_strategy),
        )
        if markup is not None and t1w
        else None
    )
    out_dir = resolve_project_path(
        args.out_dir
        or anat_subject_dir(str(args.sub_id), project=project, anat_id=str(args.anat_id)),
        project=project,
    )
    work_dir = resolve_project_work_path(
        args.work_dir
        or work_item_work_dir(
            "anat",
            module_work_root("anat", str(args.anat_id), project=project),
            sub_id=str(args.sub_id),
        ),
        project=project,
    )
    subjects_dir = resolve_project_path(
        args.freesurfer_subjects_dir
        or (
            module_derivatives_root("anat", str(args.anat_id), project=project)
            / "code"
            / "freesurfer"
        ),
        project=project,
    )
    mni_template = resolve_project_path(args.mni_template, project=project)
    if mni_template is None:
        raise SystemExit("Missing --mni-template path.")
    require_nonempty_file(mni_template, "MNI template")
    synthstrip_image = resolve_project_path(args.synthstrip_container, project=project)
    if synthstrip_image is None:
        raise SystemExit("Missing --synthstrip-container path.")
    freesurfer_image = resolve_project_path(args.freesurfer_container, project=project)
    site, _ = site_settings()
    lesion_masker_command = resolve_project_path(args.lesion_masker_command, project=project)
    ordinary_fastsurfer_image = resolve_project_path(args.fastsurfer_container, project=project)
    fastsurfer_image = ordinary_fastsurfer_image
    container = build_container(
        ContainerSettings.from_args(args),
        work_directory=work_dir,
        execution_context=execution_context,
    )
    run(
        Inputs(sub_id=str(args.sub_id), t1w=tuple(t1w), t2w=tuple(t2w)),
        Options(
            project=project,
            anat_id=str(args.anat_id),
            out_dir=out_dir,
            work_dir=work_dir,
            freesurfer_subjects_dir=subjects_dir,
            fs_subject=str(args.fs_subject or args.sub_id),
            fsaverage_template=str(args.fsaverage_template),
            selection_strategy=str(args.selection_strategy),
            surface_reconstruction_engine=str(args.surface_reconstruction_engine),
            gradient_unwarping=str(args.gradient_unwarping),
            gradient_unwarp_image=Path(site["gradient_unwarp"]),
            container_runtime=str(site["runtime"]),
            mni_template=mni_template,
            container=container,
            synthstrip_image=synthstrip_image,
            freesurfer_image=freesurfer_image,
            overwrite=bool(args.overwrite),
            lesion=bool(args.lesion),
            lesion_masker_command=lesion_masker_command,
            synthstroke_data=Path(site["synthstroke_data"]),
            fastsurfer_image=fastsurfer_image,
            msmall=msmall,
            t1w_fallback=str(args.t1w_fallback),
        ),
        execution_context=execution_context,
    )
