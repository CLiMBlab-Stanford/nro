"""Resolve the choices and inputs that shape a functional runner graph.

`resolve_input_policy` validates a BOLD run's inputs and resolves its
metadata, anatomy, and distortion correction before the runner exists.
`resolve_output_spaces` validates the requested output spaces later, after the
reference stages, so that validation errors keep their order. Stages read the
combined `FuncGraphPolicy` instead of separate local variables.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nro.definitions.hardware import resolve_gradient_unwarping
from nro.engine.anatomical_domain import AnatomicalDomain, load_anatomical_domain
from nro.engine.execution import neuroimaging_environment, require_existing_path
from nro.engine.io import read_json
from nro.engine.manifests import require_nested_manifest_output
from nro.engine.paths import anatomical_manifest_path

from .config import Inputs, Options
from .step_support import _resolve_fieldmapless_sdc_method, _resolve_sdc_reference_policy

if TYPE_CHECKING:
    from nro.definitions.hardware import GradientUnwarpingResolution
    from nro.orchestration.execution_context import ExecutionContext

LOG = logging.getLogger("func")


@dataclass(frozen=True)
class FuncGraphPolicy:
    """Resolved choices and inputs for one functional graph."""

    classifier: str
    """ICA classifier: `none`, `ica_aroma`, or `cicada`."""
    denoise_type: str
    """ICA-AROMA denoising mode label used in output names."""
    ica_enabled: bool
    """Whether an ICA classifier runs."""
    epi_metadata_sources: Sequence[Path | None]
    """Sidecars that supplied the BOLD metadata."""
    epi_input_meta: dict
    """Merged BOLD metadata."""
    gradient_resolutions: Mapping[str, GradientUnwarpingResolution]
    """Gradient-unwarping decisions by input kind."""
    gradient_resolution: GradientUnwarpingResolution
    """Gradient-unwarping decision for the BOLD run."""
    subjects_dir: Path
    """FreeSurfer subjects directory of the selected anatomy."""
    fs_subject: str
    """FreeSurfer subject of the selected anatomy."""
    anat_t1: Path
    """Observed T1w image of the selected anatomy."""
    registration_t1: Path
    """T1w image used as the registration target."""
    anat_brain_mask: Path
    """Brain mask of the selected anatomy."""
    anat_mni_template: Path
    """MNI template used by the selected anatomy."""
    t1_to_mni_xfm: Path
    """T1w-to-MNI transform of the selected anatomy."""
    fsnative_surfaces: dict[str, Path]
    """fsnative surfaces of the selected anatomy, by hemisphere and surface."""
    requested_sdc_method: str
    """Susceptibility distortion correction method requested by the configuration."""
    use_fieldmap_sdc: bool
    """Whether a reverse phase-encoding fieldmap pair corrects distortion."""
    sdc_fallback_reason: str | None
    """Why a fieldmapless method fell back, if it did."""
    use_synbold_topup: bool
    """Whether SynBOLD-DisCo supplies the TOPUP reference."""
    use_syn_fallback: bool
    """Whether fieldmapless SyN correction runs."""
    use_synbold_reference: bool
    """Whether the synthetic SynBOLD reference is used."""
    fieldmap_refinement_target: str | None
    """Target of the post-fieldmap refinement, if any."""
    do_refinement: bool
    """Whether the post-fieldmap anatomical refinement runs."""
    resolved_sdc_method: str
    """Distortion correction method recorded in outputs."""
    want_t1: bool
    """Whether T1w-space outputs were requested."""
    want_mni: bool
    """Whether MNI-space outputs were requested."""
    want_fsnative: bool
    """Whether fsnative surface outputs were requested."""
    fsaverage_space: str
    """fsaverage template name used for template surface outputs."""
    want_fsaverage: bool
    """Whether fsaverage surface outputs were requested."""
    need_surface_outputs: bool
    """Whether any surface output was requested."""

    @property
    def registration_method(self) -> str:
        """Registration route recorded in the functional manifest."""
        if self.use_syn_fallback:
            return "ants_synboldaff"
        if self.use_synbold_topup:
            return "synbold_disco_topup_create_bbregister_step"
        if self.do_refinement:
            return "topup_sbref_pe_create_bbregister_step_then_ants_syn"
        return "topup_sbref_pe_create_bbregister_step"

    @classmethod
    def from_input_policy(
        cls,
        resolved: FuncInputPolicy,
        *,
        want_t1: bool,
        want_mni: bool,
        want_fsnative: bool,
        fsaverage_space: str,
        want_fsaverage: bool,
        need_surface_outputs: bool,
    ) -> FuncGraphPolicy:
        """Combine a run's resolved inputs with its output-space choices."""
        return cls(
            classifier=resolved.classifier,
            denoise_type=resolved.denoise_type,
            ica_enabled=resolved.ica_enabled,
            epi_metadata_sources=resolved.epi_metadata_sources,
            epi_input_meta=resolved.epi_input_meta,
            gradient_resolutions=resolved.gradient_resolutions,
            gradient_resolution=resolved.gradient_resolution,
            subjects_dir=resolved.subjects_dir,
            fs_subject=resolved.fs_subject,
            anat_t1=resolved.anat_t1,
            registration_t1=resolved.registration_t1,
            anat_brain_mask=resolved.anat_brain_mask,
            anat_mni_template=resolved.anat_mni_template,
            t1_to_mni_xfm=resolved.t1_to_mni_xfm,
            fsnative_surfaces=resolved.fsnative_surfaces,
            requested_sdc_method=resolved.requested_sdc_method,
            use_fieldmap_sdc=resolved.use_fieldmap_sdc,
            sdc_fallback_reason=resolved.sdc_fallback_reason,
            use_synbold_topup=resolved.use_synbold_topup,
            use_syn_fallback=resolved.use_syn_fallback,
            use_synbold_reference=resolved.use_synbold_reference,
            fieldmap_refinement_target=resolved.fieldmap_refinement_target,
            do_refinement=resolved.do_refinement,
            resolved_sdc_method=resolved.resolved_sdc_method,
            want_t1=want_t1,
            want_mni=want_mni,
            want_fsnative=want_fsnative,
            fsaverage_space=fsaverage_space,
            want_fsaverage=want_fsaverage,
            need_surface_outputs=need_surface_outputs,
        )


@dataclass(frozen=True)
class FuncInputPolicy:
    """Inputs, metadata, anatomy, and distortion-correction choices of one BOLD run.

    `resolve_input_policy` computes these before the runner exists. Output-space
    choices are resolved later, after the reference stages, so that validation
    errors keep their order.
    """

    classifier: str
    denoise_type: str
    ica_enabled: bool
    epi_metadata_sources: Sequence[Path | None]
    epi_input_meta: dict[str, Any]
    sbref_metadata_sources: Sequence[Path | None]
    se1_metadata_sources: Sequence[Path | None]
    se2_metadata_sources: Sequence[Path | None]
    gradient_resolutions: Mapping[str, GradientUnwarpingResolution]
    gradient_resolution: GradientUnwarpingResolution
    anat_manifest: Path
    anatomical_domain: AnatomicalDomain
    anat_info: dict[str, Any]
    subjects_dir: Path
    fs_subject: str
    anat_t1: Path
    registration_t1: Path
    anat_brain_mask: Path
    anat_mni_template: Path
    t1_to_mni_xfm: Path
    fsnative_surfaces: dict[str, Path]
    env: dict[str, str]
    repetition_time: float
    requested_sdc_method: str
    use_fieldmap_sdc: bool
    sdc_method: str
    sdc_fallback_reason: str | None
    use_synbold_topup: bool
    use_syn_fallback: bool
    use_synbold_reference: bool
    fieldmap_refinement_target: str | None
    do_refinement: bool
    resolved_sdc_method: str


def resolve_input_policy(
    inputs: Inputs,
    opts: Options,
    execution_context: ExecutionContext | None,
) -> FuncInputPolicy:
    """Validate a BOLD run's inputs and resolve its anatomy and distortion correction.

    Raise SystemExit for unsupported options, missing inputs, a missing or
    invalid anatomical manifest, or BOLD metadata without a usable
    RepetitionTime.
    """
    classifier = str(opts.ica_classifier).strip().lower()
    if classifier not in {"none", "ica_aroma", "cicada"}:
        raise SystemExit(f"Unsupported ICA classifier: {classifier!r}")
    denoise_type = {
        "aggressive": "aggr",
        "nonaggressive": "nonaggr",
    }.get(str(opts.ica_regression).strip().lower())
    if denoise_type is None:
        raise SystemExit(f"Unsupported ICA regression policy: {opts.ica_regression!r}")
    ica_enabled = classifier != "none"
    require_existing_path(inputs.epi, "epi")
    require_existing_path(inputs.epi_json, "epi-json")
    assert inputs.epi_json is not None
    epi_metadata_sources = inputs.epi_metadata_sources or (inputs.epi_json,)
    for source in epi_metadata_sources:
        require_existing_path(source, "EPI metadata source")
    epi_input_meta = (
        dict(inputs.epi_metadata) if inputs.epi_metadata is not None else read_json(inputs.epi_json)
    )
    sbref_metadata_sources = inputs.sbref_metadata_sources or (
        (inputs.sbref_json,) if inputs.sbref_json is not None else ()
    )
    se1_metadata_sources = inputs.se1_metadata_sources or (
        (inputs.se1_json,) if inputs.se1_json is not None else ()
    )
    se2_metadata_sources = inputs.se2_metadata_sources or (
        (inputs.se2_json,) if inputs.se2_json is not None else ()
    )

    def acquisition_metadata(
        path: Path | None,
        explicit: dict[str, Any] | None,
        sidecar: Path | None,
    ) -> dict[str, Any]:
        if path is None:
            return {}
        if explicit is not None:
            return dict(explicit)
        return read_json(sidecar) if sidecar is not None and sidecar.is_file() else {}

    gradient_resolutions = {
        "epi": resolve_gradient_unwarping(epi_input_meta, mode=opts.gradient_unwarping),
        "sbref": resolve_gradient_unwarping(
            acquisition_metadata(inputs.sbref, inputs.sbref_metadata, inputs.sbref_json),
            mode=opts.gradient_unwarping,
        ),
        "se1": resolve_gradient_unwarping(
            acquisition_metadata(inputs.se1, inputs.se1_metadata, inputs.se1_json),
            mode=opts.gradient_unwarping,
        ),
        "se2": resolve_gradient_unwarping(
            acquisition_metadata(inputs.se2, inputs.se2_metadata, inputs.se2_json),
            mode=opts.gradient_unwarping,
        ),
    }
    gradient_resolution = gradient_resolutions["epi"]
    if any(resolution.applied for resolution in gradient_resolutions.values()):
        require_existing_path(opts.gradient_unwarp_image, "gradient-unwarping image")
    anat_manifest = anatomical_manifest_path(
        opts.sub_id,
        project=opts.project,
        anat_id=opts.anat_id,
        bids_root=None if execution_context is None else execution_context.paths.bids,
    )
    if execution_context is not None:
        anat_manifest = execution_context.input_path(anat_manifest)
    if not anat_manifest.exists():
        raise SystemExit(
            "Anatomical preprocessing must be completed before functional preprocessing.\n"
            f"Missing anatomical manifest: {anat_manifest}"
        )
    try:
        anatomical_domain, anat_info = load_anatomical_domain(anat_manifest)
    except (OSError, ValueError, TypeError) as error:
        raise SystemExit(str(error)) from error
    subjects_dir = anatomical_domain.subjects_dir
    fs_subject = anatomical_domain.fs_subject
    anat_t1 = anatomical_domain.observed_t1w
    registration_t1 = anatomical_domain.registration_t1w
    anat_brain_mask = anatomical_domain.brain_mask
    anat_mni_template = Path(str(anat_info.get("mni_template", "")).strip())
    require_existing_path(anat_mni_template, "MNI template from anatomical manifest")
    t1_to_mni_xfm = require_nested_manifest_output(
        anat_info,
        "xfms",
        "t1w_to_mni",
        manifest_path=anat_manifest,
        manifest_name="Anatomical",
    )
    require_nested_manifest_output(
        anat_info,
        "xfms",
        "mni_to_t1w",
        manifest_path=anat_manifest,
        manifest_name="Anatomical",
    )
    fsnative_surfaces = {
        f"{hemi}.{surface}": anatomical_domain.surfaces[f"{source_hemi}.{surface}"]
        for hemi, source_hemi in (("L", "lh"), ("R", "rh"))
        for surface in ("white", "pial", "midthickness")
    }
    env = neuroimaging_environment(subjects_dir=subjects_dir)
    raw_repetition_time = epi_input_meta.get("RepetitionTime")
    try:
        repetition_time = float(raw_repetition_time) if raw_repetition_time is not None else None
    except (TypeError, ValueError):
        repetition_time = None
    if repetition_time is not None and (not math.isfinite(repetition_time) or repetition_time <= 0):
        repetition_time = None
    if repetition_time is None:
        raise SystemExit("BOLD metadata require a finite positive RepetitionTime.")
    fieldmap_pair_available = all(
        p is not None
        for p in (
            inputs.se1,
            inputs.se2,
            inputs.se1_json,
            inputs.se2_json,
        )
    )
    requested_sdc_method = opts.sdc_method.strip().lower()
    if requested_sdc_method not in {"syn", "synbold_disco"}:
        raise SystemExit(f"Unknown SDC method {opts.sdc_method!r}; expected syn or synbold_disco.")
    use_fieldmap_sdc = fieldmap_pair_available
    sdc_method, sdc_fallback_reason = _resolve_fieldmapless_sdc_method(
        requested_sdc_method,
        fieldmap_pair_available=use_fieldmap_sdc,
        bold_metadata=epi_input_meta,
    )
    if sdc_fallback_reason is not None:
        LOG.warning("Susceptibility distortion correction fallback: %s", sdc_fallback_reason)
    use_synbold_disco = sdc_method == "synbold_disco"
    use_synbold_topup = use_synbold_disco and not use_fieldmap_sdc
    use_syn_fallback = sdc_method == "syn" and not use_fieldmap_sdc
    use_synbold_reference, fieldmap_refinement_target = _resolve_sdc_reference_policy(
        requested_sdc_method=sdc_method,
        fieldmap_pair_available=fieldmap_pair_available,
        fieldmap_syn_refine=opts.fieldmap_syn_refine,
    )
    do_refinement = fieldmap_refinement_target is not None
    resolved_sdc_method = "topup_sbref_pe" if use_fieldmap_sdc else sdc_method
    return FuncInputPolicy(
        classifier=classifier,
        denoise_type=denoise_type,
        ica_enabled=ica_enabled,
        epi_metadata_sources=epi_metadata_sources,
        epi_input_meta=epi_input_meta,
        sbref_metadata_sources=sbref_metadata_sources,
        se1_metadata_sources=se1_metadata_sources,
        se2_metadata_sources=se2_metadata_sources,
        gradient_resolutions=gradient_resolutions,
        gradient_resolution=gradient_resolution,
        anat_manifest=anat_manifest,
        anatomical_domain=anatomical_domain,
        anat_info=anat_info,
        subjects_dir=subjects_dir,
        fs_subject=fs_subject,
        anat_t1=anat_t1,
        registration_t1=registration_t1,
        anat_brain_mask=anat_brain_mask,
        anat_mni_template=anat_mni_template,
        t1_to_mni_xfm=t1_to_mni_xfm,
        fsnative_surfaces=fsnative_surfaces,
        env=env,
        repetition_time=repetition_time,
        requested_sdc_method=requested_sdc_method,
        use_fieldmap_sdc=use_fieldmap_sdc,
        sdc_method=sdc_method,
        sdc_fallback_reason=sdc_fallback_reason,
        use_synbold_topup=use_synbold_topup,
        use_syn_fallback=use_syn_fallback,
        use_synbold_reference=use_synbold_reference,
        fieldmap_refinement_target=fieldmap_refinement_target,
        do_refinement=do_refinement,
        resolved_sdc_method=resolved_sdc_method,
    )


def resolve_output_spaces(opts: Options, classifier: str) -> dict[str, Any]:
    """Return the output-space choices of `FuncGraphPolicy` for the requested spaces.

    Raise SystemExit when CICADA lacks MNI outputs or the requested fsaverage
    template differs from the one the anatomy selects.
    """
    requested_spaces = set(opts.output_spaces)
    want_t1 = "T1w" in requested_spaces
    want_mni = "MNI152NLin2009cAsym" in requested_spaces
    if classifier == "cicada" and not want_mni:
        raise SystemExit(
            "CICADA classification currently requires MNI152NLin2009cAsym among func output spaces."
        )
    want_fsnative = "fsnative" in requested_spaces
    requested_fsaverage = sorted(
        space for space in requested_spaces if space.startswith("fsaverage")
    )
    if requested_fsaverage and requested_fsaverage != [opts.fsaverage_template]:
        raise SystemExit(
            "Functional output spaces request "
            + ", ".join(requested_fsaverage)
            + f", but anatomy selects {opts.fsaverage_template}."
        )
    fsaverage_space = opts.fsaverage_template
    want_fsaverage = fsaverage_space in requested_spaces
    need_surface_outputs = want_fsnative or want_fsaverage
    return {
        "want_t1": want_t1,
        "want_mni": want_mni,
        "want_fsnative": want_fsnative,
        "fsaverage_space": fsaverage_space,
        "want_fsaverage": want_fsaverage,
        "need_surface_outputs": need_surface_outputs,
    }
