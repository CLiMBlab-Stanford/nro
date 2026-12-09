"""Run anatomical preprocessing for one subject."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from nro.engine.container import (
    bind_container_to_execution,
)
from nro.engine.execution import (
    collect_bind_directories,
    neuroimaging_environment,
)
from nro.engine.io import (
    require_nonempty_file,
)
from nro.engine.paths import (
    module_derivatives_root,
)
from nro.modules.anat import work_layout
from nro.modules.anat.construction import (
    plan_fsaverage_registration,
    plan_initialization,
    plan_lesion_reconstruction_inputs,
    plan_lesion_surfaces,
    plan_mni_registration,
    plan_pose_normalization,
    plan_publication,
    plan_reference_outputs,
    plan_session_staging,
    plan_subject_selection,
    plan_surface_export,
    plan_surface_reconstruction,
    plan_template_transforms,
)
from nro.modules.anat.graph_policy import resolve_graph_policy
from nro.modules.anat.inputs import (
    AnatImage,
)
from nro.modules.anat.layout import AnatLayout
from nro.orchestration.execution_context import ExecutionContext
from nro.orchestration.runner import ContainerSpec, Runner

from .msmall import MsmAllCalibration, add_msmall_plan
from .policy import (
    T1W_FALLBACK_DEFAULT,
)
from .steps import (
    _plan_session_anatomicals,
)

LOG = logging.getLogger("anat")
# Standard aseg identifiers from FreeSurferColorLUT.txt:
# https://surfer.nmr.mgh.harvard.edu/fswiki/FsTutorial/AnatomicalROI/FreeSurferColorLUT


@dataclass(frozen=True)
class Inputs:
    """Subject identity and available T1w/T2w acquisitions for anatomical construction."""

    sub_id: str
    t1w: tuple[AnatImage, ...]
    t2w: tuple[AnatImage, ...]


@dataclass(frozen=True)
class Options:
    """Resolved anatomy resources, output paths, selection strategy, and execution controls."""

    project: str
    anat_id: str
    out_dir: Path
    work_dir: Path
    freesurfer_subjects_dir: Path
    fs_subject: str
    fsaverage_template: str
    selection_strategy: str
    gradient_unwarping: str
    gradient_unwarp_image: Path
    container_runtime: str
    mni_template: Path
    container: Optional[ContainerSpec]
    synthstrip_image: Optional[Path]
    overwrite: bool
    surface_reconstruction_engine: str
    freesurfer_image: Optional[Path] = None
    lesion: bool = False
    lesion_masker_command: Optional[Path] = None
    synthstroke_data: Optional[Path] = None
    fastsurfer_image: Optional[Path] = None
    msmall: MsmAllCalibration | None = None
    t1w_fallback: str = T1W_FALLBACK_DEFAULT


def build_module(
    inputs: Inputs,
    opts: Options,
    *,
    execution_context: ExecutionContext | None = None,
) -> Runner:
    """Construct the anatomical DAG, optionally routing writes to a selected owner.

    The caller authorizes the context. Raw inputs stay in the shared BIDS tree;
    public outputs, session copies, FreeSurfer files, and work stay with the owner.
    """
    policy = resolve_graph_policy(inputs, opts, execution_context=execution_context)
    opts = policy.opts
    all_images = list(policy.all_images)
    synthetic_t1w = policy.synthetic_t1w
    lesion_masker_command = policy.lesion_masker_command
    lesion_masker_module = policy.lesion_masker_module
    synthstroke_data = policy.synthstroke_data
    mni_brain_template = policy.mni_brain_template
    mni_brain_mask = policy.mni_brain_mask
    gradient_resolutions = policy.gradient_resolutions
    public_inputs = list(policy.public_inputs)
    env = neuroimaging_environment(subjects_dir=opts.freesurfer_subjects_dir)
    require_nonempty_file(Path(env["FS_LICENSE"]), "FreeSurfer license")
    binds = collect_bind_directories(policy.bind_candidates(env))
    runner = Runner(
        module_name="Anatomical Module",
        container=bind_container_to_execution(opts.container, execution_context),
        binds=binds,
        logger=LOG,
        execution_context=execution_context,
    )
    layout = AnatLayout.for_options(
        opts,
        inputs.sub_id,
        runner.declare_work_root(opts.work_dir, move=work_layout.move),
    )
    derivative_root = module_derivatives_root(
        "anat",
        opts.anat_id,
        project=opts.project,
        bids_root=None if execution_context is None else execution_context.paths.bids,
    )
    if execution_context is not None:
        derivative_root = execution_context.output_path(derivative_root)

    initialization = plan_initialization(
        opts=opts,
        layout=layout,
        synthetic_t1w=synthetic_t1w,
        derivative_root=derivative_root,
        require_commands=runner.require_cmds,
    )
    runner.add_steps(initialization.steps)

    session_plans = _plan_session_anatomicals(
        images=all_images,
        project=opts.project,
        anat_id=opts.anat_id,
        sub_id=inputs.sub_id,
        work_directory=layout.work_directory,
        execution_context=execution_context,
    )
    session_staging = plan_session_staging(
        opts=opts,
        layout=layout,
        session_plans=session_plans,
        gradient_resolutions=gradient_resolutions,
        env=env,
        run_child=runner.run_child,
    )
    runner.add_steps(session_staging.steps)
    gradient_corrected_sources = session_staging.products.gradient_corrected_sources
    selection = plan_subject_selection(
        opts=opts,
        inputs=inputs,
        layout=layout,
        session_plans=session_plans,
        gradient_corrected_sources=gradient_corrected_sources,
        synthetic_t1w=synthetic_t1w,
        env=env,
        run_child=runner.run_child,
    )
    runner.add_steps(selection.steps)
    copied_session_files = selection.products.copied_session_files
    lesion_raw_t1_selected = selection.products.lesion_raw_t1_selected
    pose_normalization = plan_pose_normalization(
        selection=selection.products,
        env=env,
        inputs=inputs,
        layout=layout,
        mni_brain_mask=mni_brain_mask,
        mni_brain_template=mni_brain_template,
        opts=opts,
    )
    runner.add_steps(pose_normalization.steps)
    subj_t1 = pose_normalization.products.subj_t1
    subj_t2 = pose_normalization.products.subj_t2
    reference_outputs = plan_reference_outputs(
        pose_normalization=pose_normalization.products,
        selection=selection.products,
        env=env,
        inputs=inputs,
        layout=layout,
        opts=opts,
        synthetic_t1w=synthetic_t1w,
    )
    runner.add_steps(reference_outputs.steps)
    lesion_synthsr_input = reference_outputs.products.lesion_synthsr_input
    subject_anat = reference_outputs.products.subject_anat

    lesion_reconstruction_inputs = plan_lesion_reconstruction_inputs(
        pose_normalization=pose_normalization.products,
        env=env,
        inputs=inputs,
        layout=layout,
        lesion_masker_command=lesion_masker_command,
        lesion_masker_module=lesion_masker_module,
        lesion_raw_t1_selected=lesion_raw_t1_selected,
        lesion_synthsr_input=lesion_synthsr_input,
        opts=opts,
        synthstroke_data=synthstroke_data,
        run_child=runner.run_child,
    )
    runner.add_steps(lesion_reconstruction_inputs.steps)
    lesion_mask = lesion_reconstruction_inputs.products.lesion_mask
    surface_reconstruction = plan_surface_reconstruction(
        lesion_reconstruction_inputs=lesion_reconstruction_inputs.products,
        derivative_root=derivative_root,
        env=env,
        inputs=inputs,
        layout=layout,
        opts=opts,
        subj_t1=subj_t1,
        subject_anat=subject_anat,
        run_child=runner.run_child,
    )
    runner.add_steps(surface_reconstruction.steps)
    subject_t1 = surface_reconstruction.products.subject_t1
    surface_export = plan_surface_export(
        env=env,
        layout=layout,
        opts=opts,
        subject_t1=subject_t1,
    )
    runner.add_steps(surface_export.steps)
    exported_surfaces = surface_export.products.exported_surfaces
    lesion_scaffold_surfaces = surface_export.products.lesion_scaffold_surfaces

    fsaverage_registration = plan_fsaverage_registration(
        env=env,
        layout=layout,
        lesion_scaffold_surfaces=lesion_scaffold_surfaces,
        opts=opts,
    )
    runner.add_steps(fsaverage_registration.steps)
    fsaverage_xfms = fsaverage_registration.products.fsaverage_xfms

    msmall_outputs: dict[str, object] | None = None
    if opts.msmall is not None:
        assert subj_t1 is not None and subj_t2 is not None
        # The HCP stages read and extend one study tree, so they share its directory.
        runner.share_work_directory("msmall")
        msmall_outputs = add_msmall_plan(
            runner,
            calibration=opts.msmall,
            subject=inputs.sub_id,
            out_dir=opts.out_dir,
            work_dir=opts.work_dir,
            license_path=Path(env["FS_LICENSE"]),
            structural_t1w=subj_t1,
            structural_t2w=subj_t2,
            structural_brain_mask=layout.brain_mask,
            native_registration_spheres={
                hemi: Path(exported_surfaces[f"{hemi}.sphere.reg"]) for hemi in ("lh", "rh")
            },
            env=env,
            force=opts.overwrite,
        )

    lesion_surfaces = plan_lesion_surfaces(
        surface_export=surface_export.products,
        env=env,
        layout=layout,
        lesion_mask=lesion_mask,
        opts=opts,
    )
    runner.add_steps(lesion_surfaces.steps)

    template_transforms = plan_template_transforms(
        fsaverage_registration=fsaverage_registration.products,
        opts=opts,
    )
    runner.add_steps(template_transforms.steps)
    t1_fsaverage_xfms = template_transforms.products.t1_fsaverage_xfms

    mni_registration = plan_mni_registration(
        surface_reconstruction=surface_reconstruction.products,
        env=env,
        layout=layout,
        mni_brain_mask=mni_brain_mask,
        mni_brain_template=mni_brain_template,
        opts=opts,
    )
    runner.add_steps(mni_registration.steps)
    publication = plan_publication(
        pose_normalization=pose_normalization.products,
        reference_outputs=reference_outputs.products,
        mni_registration=mni_registration.products,
        lesion_surfaces=lesion_surfaces.products,
        lesion_reconstruction_inputs=lesion_reconstruction_inputs.products,
        surface_export=surface_export.products,
        surface_reconstruction=surface_reconstruction.products,
        copied_session_files=copied_session_files,
        execution_context=execution_context,
        fsaverage_xfms=fsaverage_xfms,
        gradient_resolutions=gradient_resolutions,
        inputs=inputs,
        layout=layout,
        msmall_outputs=msmall_outputs,
        opts=opts,
        public_inputs=public_inputs,
        synthetic_t1w=synthetic_t1w,
        t1_fsaverage_xfms=t1_fsaverage_xfms,
    )
    runner.add_steps(publication.steps)

    return runner


def run(
    inputs: Inputs,
    opts: Options,
    *,
    execution_context: ExecutionContext | None = None,
) -> None:
    """Construct the module graph and execute it through the shared runner.

    Freshness is evaluated after graph construction. Processing and validation
    errors propagate to the caller; partial private outputs can support resumption.
    """
    runner_started = time.perf_counter()
    runner = build_module(inputs, opts, execution_context=execution_context)
    runner.execute_graph(started_at=runner_started)
