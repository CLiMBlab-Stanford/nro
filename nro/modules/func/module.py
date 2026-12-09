"""Build the preprocessing graph for one BOLD run.

- Susceptibility distortion correction (SDC) from a blip-reversed spin-echo EPI pair using FSL topup
  with explicit warp outputs (topup --dfout/--jacout).
- Construct a robust BOLD reference with provisional motion correction, then estimate the final
  MCFLIRT transforms directly from the raw BOLD to that reference.
- Optionally diagnose and remove signal shared by simultaneous multiband slices in native space
  with the official MARSS implementation before the ordinary preprocessing graph.
- Qualify an available SBRef against the robust BOLD reference; use the robust reference when the
  SBRef is absent or fails metadata, geometry, transform, overlap, or similarity checks.
- Derive a target-acquisition warp from TOPUP's Hz field using the functional readout time, keep
  TOPUP in a stable fieldmap frame, and refine the corrected functional-reference pose against
  the corrected spin-echo median before conjugating the complete SDC chain into reference space.
- Boundary-based registration (FreeSurfer bbregister) on the selected undistorted reference.
- When a fieldmap pair is available and `fieldmap_syn_refine` is set, an ANTs SyN
  refinement is estimated before the final BOLD-to-T1 resampling.
- Single-interpolation 4D resampling with the complete spatial warp and one
  MCFLIRT transform per volume using AFNI 3dNwarpApply.
- Optional ICA component classification with ICA-AROMA or CICADA, followed by
  matched component regression (ICA-AROMA by default).
- Confounds TSV/JSON generation from the registered or ICA-AROMA-cleaned BOLD.

Requirements:
- FSL must support `topup --dfout` and `topup --jacout`.
- Any selected SBRef must have phase-encoding and readout metadata compatible with the BOLD run.
"""

from __future__ import annotations

import logging
import time
from dataclasses import replace
from pathlib import Path

from nro.engine.container import (
    bind_container_to_execution,
)
from nro.engine.execution import (
    collect_bind_directories,
)
from nro.engine.image_paths import nifti_stem
from nro.engine.images import (
    nifti_spatial_shape,
    nifti_volume_count,
)
from nro.engine.paths import (
    functional_manifest_path,
    module_derivatives_root,
)
from nro.orchestration.execution_context import ExecutionContext
from nro.orchestration.runner import Runner

from . import work_layout
from .config import Inputs, Options
from .construction import (
    plan_anatomical_refinement,
    plan_confounds_and_ica,
    plan_distortion_correction,
    plan_fsaverage_spheres,
    plan_initialization,
    plan_input_preparation,
    plan_publication,
    plan_reference_preparation,
    plan_registration,
    plan_registration_qc,
    plan_space_outputs,
    plan_surface_outputs,
    plan_t1_reference,
)
from .graph_policy import FuncGraphPolicy, resolve_input_policy, resolve_output_spaces
from .layout import FuncLayout

LOG = logging.getLogger("func")


def build_module(
    inputs: Inputs,
    opts: Options,
    *,
    execution_context: ExecutionContext | None = None,
) -> Runner:
    """Construct the functional DAG using fixed anatomy and output-owner selections.

    The caller authorizes an optional execution context. Anatomical paths come
    from the selected producer's manifest; all new outputs belong to this attempt.
    """
    if execution_context is not None:
        if execution_context.project != opts.project:
            raise ValueError("Functional project differs from its execution context")
        opts = replace(
            opts,
            out_dir=execution_context.output_path(opts.out_dir),
            work_dir=execution_context.output_path(opts.work_dir, private=True),
        )
    resolved = resolve_input_policy(inputs, opts, execution_context)
    binds = collect_bind_directories(
        [
            inputs.sbref,
            inputs.epi,
            inputs.se1,
            inputs.se2,
            inputs.se1_json,
            inputs.se2_json,
            inputs.epi_json,
            inputs.sbref_json,
            *resolved.epi_metadata_sources,
            *resolved.sbref_metadata_sources,
            *resolved.se1_metadata_sources,
            *resolved.se2_metadata_sources,
            resolved.anat_t1,
            resolved.registration_t1,
            resolved.anat_brain_mask,
            opts.ica_aroma_cmd,
            (resolved.subjects_dir if resolved.subjects_dir.exists() else None),
            Path(resolved.env["FS_LICENSE"])
            if Path(resolved.env["FS_LICENSE"]).is_file()
            else None,
            opts.out_dir,
            opts.work_dir,
            opts.gradient_unwarp_image if resolved.gradient_resolution.applied else None,
            *(
                resolution.coefficients
                for resolution in resolved.gradient_resolutions.values()
                if resolution.applied
            ),
        ]
    )
    runner = Runner(
        module_name="Functional Module",
        container=bind_container_to_execution(opts.container, execution_context),
        binds=binds,
        logger=LOG,
        execution_context=execution_context,
    )
    opts = replace(
        opts, work_directories=runner.declare_work_root(opts.work_dir, move=work_layout.move)
    )
    derivative_root = module_derivatives_root(
        "func",
        opts.func_id,
        project=opts.project,
        bids_root=None if execution_context is None else execution_context.paths.bids,
    )
    if execution_context is not None:
        derivative_root = execution_context.output_path(derivative_root)
    base_cmds = [
        "fslmerge",
        "fslmaths",
        "fslroi",
        "mcflirt",
        "flirt",
        "convert_xfm",
        "mri_convert",
        "mris_convert",
        "antsRegistration",
        "antsApplyTransforms",
        "convertwarp",
        "applywarp",
        "wb_command",
        "N4BiasFieldCorrection",
        "3dNwarpApply",
        "3drefit",
        "fslcpgeom",
    ]
    if resolved.ica_enabled:
        base_cmds.extend(("bet", "fsl_regfilt", "fslinfo", "fslstats", "melodic"))
    initialization = plan_initialization(
        opts=opts,
        derivative_root=derivative_root,
        gradient_unwarping=resolved.gradient_resolution,
        required_commands=(
            base_cmds
            if resolved.use_syn_fallback
            else [*base_cmds, "topup", "bbregister", "tkregister2"]
        ),
        require_commands=runner.require_cmds,
    )
    runner.add_steps(initialization.steps)
    configuration = initialization.products.configuration
    LOG.info(
        "Susceptibility distortion correction: base=%s refinement=%s",
        "fieldmap" if resolved.use_fieldmap_sdc else resolved.sdc_method,
        resolved.fieldmap_refinement_target or "none",
    )
    LOG.info(
        "SynBOLD-DisCo synthetic reference: %s",
        "enabled (fieldmapless fallback)" if resolved.use_synbold_reference else "disabled",
    )
    run_stem = nifti_stem(inputs.epi)
    layout = FuncLayout(
        opts=opts,
        run_stem=run_stem,
        classifier=resolved.classifier,
        denoise_type=resolved.denoise_type,
    )
    source_volume_count = nifti_volume_count(inputs.epi)
    source_spatial_shape = nifti_spatial_shape(inputs.epi)
    source_fieldmap_geometry = (
        {
            kind: (nifti_spatial_shape(path), nifti_volume_count(path))
            for kind, path in (("se1", inputs.se1), ("se2", inputs.se2))
            if path is not None
        }
        if inputs.se1 is not None and inputs.se2 is not None
        else {}
    )
    source_inputs = inputs
    preparation = plan_input_preparation(
        opts=opts,
        inputs=inputs,
        epi_metadata=resolved.epi_input_meta,
        gradient_resolutions=resolved.gradient_resolutions,
        environment=resolved.env,
        run_stem=run_stem,
        run_base=layout.run_base,
        source_volume_count=source_volume_count,
        run_child=runner.run_child,
    )
    runner.add_steps(preparation.steps)
    inputs = preparation.products.inputs
    epi_for_proc = preparation.products.processing_bold
    final_resampling_source = preparation.products.resampling_source
    processing_volume_count = preparation.products.processing_volume_count
    gradient_relative_warp = preparation.products.gradient_relative_warp
    gradient_dir = preparation.products.gradient_directory
    marss_outputs = preparation.products.marss

    reference = plan_reference_preparation(
        opts=opts,
        inputs=inputs,
        processing_bold=epi_for_proc,
        processing_volume_count=processing_volume_count,
        run_stem=run_stem,
        motion_directory=layout.mc_dir,
        environment=resolved.env,
        epi_metadata=resolved.epi_input_meta,
        sbref_metadata_sources=resolved.sbref_metadata_sources,
        gradient_relative_warp=gradient_relative_warp,
        gradient_directory=gradient_dir,
        run_child=runner.run_child,
    )
    runner.add_steps(reference.steps)
    robust_ref = reference.products.robust_reference
    robust_reference_metadata = reference.products.robust_metadata
    selected_reference_image = reference.products.selected_reference
    epi_to_reference = reference.products.epi_to_reference
    selected_reference_metadata = reference.products.selected_metadata
    gradient_afni_warp = reference.products.gradient_afni_warp
    reg_ref_tag = "regRef"
    policy = FuncGraphPolicy.from_input_policy(
        resolved, **resolve_output_spaces(opts, resolved.classifier)
    )
    LOG.info("Output spaces requested: %s", ", ".join(opts.output_spaces))
    fsaverage_spheres = plan_fsaverage_spheres(
        anat_info=resolved.anat_info,
        anat_manifest=resolved.anat_manifest,
        env=resolved.env,
        opts=opts,
        policy=policy,
    )
    runner.add_steps(fsaverage_spheres.steps)
    fsnative_to_fsaverage_spheres = fsaverage_spheres.products.spheres

    publication_manifest = functional_manifest_path(
        opts.sub_id,
        layout.run_base,
        project=opts.project,
        func_id=opts.func_id,
        ses_id=opts.ses_id,
        bids_root=None if execution_context is None else execution_context.paths.bids,
    )
    if execution_context is not None:
        publication_manifest = execution_context.output_path(publication_manifest)

    t1_ref = layout.t1_grid_target
    distortion_correction = plan_distortion_correction(
        env=resolved.env,
        epi_to_reference=epi_to_reference,
        inputs=inputs,
        layout=layout,
        opts=opts,
        policy=policy,
        reg_ref_tag=reg_ref_tag,
        robust_ref=robust_ref,
        run_stem=run_stem,
        selected_reference_image=selected_reference_image,
        source_fieldmap_geometry=source_fieldmap_geometry,
        source_spatial_shape=source_spatial_shape,
        run_child=runner.run_child,
    )
    runner.add_steps(distortion_correction.steps)
    ants_forward_xfm = distortion_correction.products.ants_forward_xfm
    epi_mc_ref = distortion_correction.products.epi_mc_ref
    fieldmap_hz_in_t1 = distortion_correction.products.fieldmap_hz_in_t1
    fieldmap_transfer_details = distortion_correction.products.fieldmap_transfer_details
    fsl_mat = distortion_correction.products.fsl_mat
    jac_sbref = distortion_correction.products.jac_sbref
    pe_residual_details = distortion_correction.products.pe_residual_details
    reg_ref_dc_ref = distortion_correction.products.reg_ref_dc_ref
    reg_ref_dist_ref = distortion_correction.products.reg_ref_dist_ref
    se2sbref_mat = distortion_correction.products.se2sbref_mat
    synbold_rigid_qc = distortion_correction.products.synbold_rigid_qc
    synthetic_ref = distortion_correction.products.synthetic_ref
    topup_native = distortion_correction.products.topup_native
    topup_to_reg_ref_refined_mat = distortion_correction.products.topup_to_reg_ref_refined_mat
    warp_bold_to_reg_ref = distortion_correction.products.warp_bold_to_reg_ref
    warp_sbref = distortion_correction.products.warp_sbref
    warp_sbref2t1 = distortion_correction.products.warp_sbref2t1
    # Output grid
    t1_reference = plan_t1_reference(
        env=resolved.env,
        fsl_mat=fsl_mat,
        inputs=inputs,
        layout=layout,
        opts=opts,
        policy=policy,
        run_stem=run_stem,
        t1_ref=t1_ref,
    )
    runner.add_steps(t1_reference.steps)
    t1_ref = t1_reference.products.t1_ref
    registration = plan_registration(
        ants_forward_xfm=ants_forward_xfm,
        env=resolved.env,
        epi_mc_ref=epi_mc_ref,
        epi_to_reference=epi_to_reference,
        layout=layout,
        opts=opts,
        policy=policy,
        reg_ref_dc_ref=reg_ref_dc_ref,
        reg_ref_dist_ref=reg_ref_dist_ref,
        run_stem=run_stem,
        se2sbref_mat=se2sbref_mat,
        t1_ref=t1_ref,
        topup_native=topup_native,
        topup_to_reg_ref_refined_mat=topup_to_reg_ref_refined_mat,
        warp_bold_to_reg_ref=warp_bold_to_reg_ref,
        warp_sbref=warp_sbref,
        warp_sbref2t1=warp_sbref2t1,
        run_child=runner.run_child,
    )
    runner.add_steps(registration.steps)
    ants_forward_xfm = registration.products.ants_forward_xfm
    base_ref_in_t1 = registration.products.base_ref_in_t1
    base_static_warp = registration.products.base_static_warp
    pre_nonlinear_ref_in_t1 = registration.products.pre_nonlinear_ref_in_t1
    syn_moving = registration.products.syn_moving
    syn_refine_fnirt_warp = registration.products.syn_refine_fnirt_warp
    syn_work = registration.products.syn_work
    warp_regref2t1_refined = registration.products.warp_regref2t1_refined
    warp_sbref2t1_refined = registration.products.warp_sbref2t1_refined
    anatomical_refinement = plan_anatomical_refinement(
        ants_forward_xfm=ants_forward_xfm,
        base_ref_in_t1=base_ref_in_t1,
        base_static_warp=base_static_warp,
        env=resolved.env,
        layout=layout,
        opts=opts,
        policy=policy,
        run_stem=run_stem,
        syn_refine_fnirt_warp=syn_refine_fnirt_warp,
        syn_work=syn_work,
        t1_ref=t1_ref,
        warp_regref2t1_refined=warp_regref2t1_refined,
        warp_sbref2t1_refined=warp_sbref2t1_refined,
        warp_sbref2t1_refined_planned=layout.epi_to_t1_warp_planned,
        run_child=runner.run_child,
    )
    runner.add_steps(anatomical_refinement.steps)
    warp_regref2t1_refined = anatomical_refinement.products.warp_regref2t1_refined
    warp_sbref2t1_refined = anatomical_refinement.products.warp_sbref2t1_refined

    assert (
        pre_nonlinear_ref_in_t1 is not None
        and warp_sbref2t1_refined is not None
        and warp_regref2t1_refined is not None
    )
    registration_qc = plan_registration_qc(
        base_ref_in_t1=base_ref_in_t1,
        env=resolved.env,
        fieldmap_hz_in_t1=fieldmap_hz_in_t1,
        layout=layout,
        opts=opts,
        policy=policy,
        pre_nonlinear_ref_in_t1=pre_nonlinear_ref_in_t1,
        syn_moving=syn_moving,
        t1_ref=t1_ref,
        topup_native=topup_native,
        warp_regref2t1_refined=warp_regref2t1_refined,
        warp_sbref2t1_refined=warp_sbref2t1_refined,
    )
    runner.add_steps(registration_qc.steps)

    space_outputs = plan_space_outputs(
        aroma_clean=layout.ica_clean,
        aroma_clean_mean=layout.ica_clean_mean,
        aroma_clean_mean_mni=layout.ica_clean_mean_mni,
        aroma_clean_mni=layout.ica_clean_mni,
        aroma_dir=layout.ica_dir,
        aroma_mni_dir=layout.ica_mni_dir,
        aroma_t1_dir=layout.ica_t1_dir,
        compute_t1=True,
        env=resolved.env,
        epi_for_proc=epi_for_proc,
        epi_mni=layout.resampled_mni,
        epi_t1=layout.resampled_t1,
        final_resampling_source=final_resampling_source,
        gradient_afni_warp=gradient_afni_warp,
        layout=layout,
        opts=opts,
        policy=policy,
        repetition_time=resolved.repetition_time,
        robust_ref=robust_ref,
        syn_moving=syn_moving,
        t1_ref=t1_ref,
        warp_regref2t1_refined=warp_regref2t1_refined,
        warp_sbref2t1_refined=warp_sbref2t1_refined,
        runner=runner,
        run_child=runner.run_child,
    )
    runner.add_steps(space_outputs.steps)
    final_masks = space_outputs.products.final_masks
    final_sources_4d = space_outputs.products.final_sources_4d
    final_sources_mean = space_outputs.products.final_sources_mean

    confounds_and_ica = plan_confounds_and_ica(
        aroma_t1_dir=layout.ica_t1_dir,
        final_masks=final_masks,
        final_sources_4d=final_sources_4d,
        final_sources_mean=final_sources_mean,
        jac_sbref=jac_sbref,
        layout=layout,
        opts=opts,
        policy=policy,
        reg_ref_tag=reg_ref_tag,
        repetition_time=resolved.repetition_time,
        synbold_rigid_qc=synbold_rigid_qc,
        synthetic_ref=synthetic_ref,
        topup_native=topup_native,
        warp_bold_to_reg_ref=warp_bold_to_reg_ref,
        warp_sbref=warp_sbref,
    )
    runner.add_steps(confounds_and_ica.steps)
    confounds_source_4d = confounds_and_ica.products.confounds_source_4d

    surface_outputs = plan_surface_outputs(
        anatomical_domain=resolved.anatomical_domain,
        confounds_source_4d=confounds_source_4d,
        env=resolved.env,
        final_sources_4d=final_sources_4d,
        fsnative_to_fsaverage_spheres=fsnative_to_fsaverage_spheres,
        layout=layout,
        opts=opts,
        policy=policy,
        preproc_fsaverage=layout.preproc_fsaverage,
    )
    runner.add_steps(surface_outputs.steps)

    publication = plan_publication(
        anat_manifest=resolved.anat_manifest,
        anatomical_domain=resolved.anatomical_domain,
        aroma_t1_dir=layout.ica_t1_dir,
        configuration=configuration,
        fieldmap_transfer_details=fieldmap_transfer_details,
        layout=layout,
        marss_outputs=marss_outputs,
        opts=opts,
        pe_residual_details=pe_residual_details,
        policy=policy,
        preproc_fsaverage=layout.preproc_fsaverage,
        publication_manifest=publication_manifest,
        registration_method=policy.registration_method,
        robust_reference_metadata=robust_reference_metadata,
        selected_reference_metadata=selected_reference_metadata,
        source_inputs=source_inputs,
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
