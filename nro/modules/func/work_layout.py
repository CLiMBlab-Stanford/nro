"""Map older functional WORK layouts to per-step work directories.

Each functional step keeps its intermediates in its own directory below the
run's work directory, and the directory name is the step key. Older layouts
grouped files by topic, so several steps shared a directory. ``move`` maps a
path relative to the run's work directory under an older layout to its current
path, so saved runner contracts keep matching after the move. Rules apply in
order, and the first match wins.
"""

from __future__ import annotations

import re

_MOVES: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern), replacement)
    for pattern, replacement in (
        (r"^initialized\.complete$", r"initialize/initialized.complete"),
        (r"^configuration\.json$", r"configuration/configuration.json"),
        (r"^dependencies\.complete$", r"dependencies/dependencies.complete"),
        (r"^marss/motion(/.+)?$", r"marss-motion\1"),
        (r"^mc/([^/]+_mc_pull\.aff12\.1D)$", r"mc-pull/\1"),
        (r"^qc/([^/]+_space-T1w_desc-preproc_mean\.nii\.gz)$", r"qc-t1w-mean/\1"),
        (
            r"^qc/([^/]+_space-MNI152NLin2009cAsym_desc-preproc_mean\.nii\.gz)$",
            r"qc-mni-mean/\1",
        ),
        (
            r"^qc/([^/]+_space-MNI152NLin2009cAsym_desc-brain_mask\.nii\.gz)$",
            r"qc-mni-mask/\1",
        ),
        (r"^resampling_(t1w|mni)/(warp_world\.nii\.gz)$", r"resampling-\1-world/\2"),
        (r"^resampling_(t1w|mni)/(warp_afni_lps\.nii\.gz)$", r"resampling-\1-afni/\2"),
        (r"^surf/([^/]+_space-fsnative_hemi-(L|R)_[^/]+)$", r"surface-fsnative-\2/\1"),
        (
            r"^surf/([^/]+_hemi-(L|R)_desc-(preproc_unmasked|validAnatomicalDomain_roi)[^/]*)$",
            r"surface-fsaverage-\2/\1",
        ),
        (
            r"^surf/fsaverage_spheres/(subject_hemi-(L|R)_[^/]+)$",
            r"sphere-registration-\2/\1",
        ),
        (
            r"^surf/fsaverage_spheres/([^/]+_hemi-(L|R)_sphere\.surf\.gii)$",
            r"sphere-template-\2/\1",
        ),
        ("^gradient_unwarping/bold/([^/]+_gradient_world\\.nii\\.gz)$", "gradient-bold-world/\\1"),
        (
            "^gradient_unwarping/bold/([^/]+_gradient_afni_lps\\.nii\\.gz)$",
            "gradient-bold-afni/\\1",
        ),
        ("^gradient_unwarping/([^/]+)(/.+)?$", "gradient-\\1\\2"),
        ("^synbold_disco/T1_brain\\.nii\\.gz$", "synbold-t1/T1_brain.nii.gz"),
        ("^synbold_disco/rigid_registration(/.+)?$", "synbold-rigid\\1"),
        ("^synbold_disco(/.+)?$", "synbold-synthesis\\1"),
        (
            "^pose/se2[^/]+_6dof_qc/fixed_support_mask\\.nii\\.gz$",
            "pose-support-mask/fixed_support_mask.nii.gz",
        ),
        ("^pose/(se2[^/]+_6dof(\\.mat|_qc(/.+)?))$", "pose-se-to-ref/\\1"),
        ("^pose/se_match_ref\\.nii\\.gz$", "pose-se-match/se_match_ref.nii.gz"),
        ("^pose/(epiRef2topup_6dof\\.mat)$", "pose-bold-ref-to-topup/\\1"),
        ("^pose/([^/]+2se_6dof\\.mat)$", "pose-ref-to-se/\\1"),
        ("^pose/([^/]+2topup_6dof\\.mat)$", "pose-ref-to-topup/\\1"),
        (
            "^pose/([^/]+2topup_postdc_6dof(\\.mat|_qc\\.json|_header\\.[^/]+))$",
            "pose-postdc-refine/\\1",
        ),
        ("^pose/(topup2[^/]+_postdcRefined_6dof\\.mat)$", "pose-topup-to-ref-refined/\\1"),
        ("^pose/(topup2[^/]+_6dof\\.mat)$", "pose-topup-to-ref/\\1"),
        ("^topup_[a-z_]+_native/(se_unwarped_median\\.nii\\.gz)$", "topup-se-median/\\1"),
        (
            "^topup_[a-z_]+_native/([^/]+_registrationReadout_shift_vox\\.nii\\.gz)$",
            "topup-ref-shift/\\1",
        ),
        (
            "^topup_[a-z_]+_native/(WarpField_[^/]+_registrationReadout\\.nii\\.gz)$",
            "topup-ref-warp/\\1",
        ),
        (
            "^topup_[a-z_]+_native/(WarpField_[^/]+_registrationReadout_postRigid\\.nii\\.gz)$",
            "topup-ref-warp-rigid/\\1",
        ),
        (
            "^topup_[a-z_]+_native/(WarpField_[^/]+_registrationReadout_complete\\.nii\\.gz)$",
            "topup-ref-warp-complete/\\1",
        ),
        (
            "^topup_[a-z_]+_native/([^/]+_dc_initial_topupSpace\\.nii\\.gz)$",
            "topup-ref-initial-dc/\\1",
        ),
        (
            "^topup_[a-z_]+_native/([^/]+_dc_postRigid_topupSpace\\.nii\\.gz)$",
            "pose-postdc-refine/\\1",
        ),
        ("^topup_[a-z_]+_native/(bold_target_shift_vox\\.nii\\.gz)$", "topup-bold-shift/\\1"),
        ("^topup_[a-z_]+_native/(WarpField_bold_targetReadout\\.nii\\.gz)$", "topup-bold-warp/\\1"),
        (
            "^topup_[a-z_]+_native/(WarpField_bold_postRigid\\.nii\\.gz)$",
            "topup-bold-warp-rigid/\\1",
        ),
        (
            "^topup_[a-z_]+_native/(WarpField_bold_complete\\.nii\\.gz)$",
            "topup-bold-warp-complete/\\1",
        ),
        (
            "^topup_[a-z_]+_native/pe_residual_to_corrected_se/overlap_mask\\.nii\\.gz$",
            "pe-overlap/overlap_mask.nii.gz",
        ),
        (
            "^topup_[a-z_]+_native/pe_residual_to_corrected_se/pe_aligned/moving_reference\\.nii\\.gz$",
            "pe-aligned-moving/moving_reference.nii.gz",
        ),
        (
            "^topup_[a-z_]+_native/pe_residual_to_corrected_se/pe_aligned/fixed_corrected_se\\.nii\\.gz$",
            "pe-aligned-fixed/fixed_corrected_se.nii.gz",
        ),
        (
            "^topup_[a-z_]+_native/pe_residual_to_corrected_se/pe_aligned/overlap_mask\\.nii\\.gz$",
            "pe-aligned-mask/overlap_mask.nii.gz",
        ),
        ("^topup_[a-z_]+_native/pe_residual_to_corrected_se/pe_aligned/ants(/.+)?$", "pe-ants\\1"),
        (
            "^topup_[a-z_]+_native/pe_residual_to_corrected_se/(residual_itk_warp\\.nii\\.gz)$",
            "pe-residual-itk/\\1",
        ),
        (
            "^topup_[a-z_]+_native/pe_residual_to_corrected_se/(residual_fnirt_warp\\.nii\\.gz)$",
            "pe-residual-fnirt/\\1",
        ),
        ("^sdc/([^/]+_dc\\.nii\\.gz)$", "sdc-reference-corrected/\\1"),
        ("^sdc/([^/]+_dc_jac\\.nii\\.gz)$", "sdc-reference-jacobian/\\1"),
        ("^sdc/([^/]+_dc_ref_n4\\.nii\\.gz)$", "sdc-reference-n4/\\1"),
        ("^sdc/([^/]+_fieldmap_Hz_[^/]+\\.nii\\.gz)$", "sdc-fieldmap-hz/\\1"),
        ("^sdc/(WarpField_boldToRegRef\\.nii\\.gz)$", "sdc-bold-warp/\\1"),
        ("^sdc/(Jacobian_[^/]+_tmp8\\.nii\\.gz|junk_warp\\.nii\\.gz)$", "sdc-jacobian-raw/\\1"),
        ("^sdc/(Jacobian_[^/]+Space\\.nii\\.gz)$", "sdc-jacobian/\\1"),
        ("^sdc/(WarpField_[^/]+Space\\.nii\\.gz)$", "sdc-reference-warp/\\1"),
        ("^reg/ants_syn(/.+)?$", "reg-syn\\1"),
        ("^reg/ants_syn_refine(/.+)?$", "reg-syn-refine\\1"),
        ("^reg/whole_brain_rigid(/.+)?$", "reg-rigid/whole_brain_rigid\\1"),
    )
)


_REGISTRATION_KEYS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern), key)
    for pattern, key in (
        (r"_T1ToMNI_itk_warp\.nii\.gz$", "reg-t1-to-mni-itk-warp"),
        (r"_T1ToMNI_fnirt_warp\.nii\.gz$", "reg-t1-to-mni-fnirt-warp"),
        (r"_EPIToMNI_warp\.nii\.gz$", "reg-epi-to-mni-warp"),
        (r"_RegRefToMNI_warp\.nii\.gz$", "reg-ref-to-mni-warp"),
        (r"_EPIToT1w_warp\.nii\.gz$", "reg-epi-to-t1w-warp"),
        (r"_mni_2mm\.nii\.gz$", "reg-mni-reference"),
        (r"_fs_t1_grid_epi_vox\.nii\.gz$", "reg-fs-t1-grid"),
        (r"_fs_t1_native\.nii\.gz$", "reg-fs-t1-native"),
        (r"_t1_grid_epi_vox\.nii\.gz$", "reg-t1-grid"),
        (r"_t1_native\.nii\.gz$", "reg-t1-native"),
        (r"_t1_brain_mask\.nii\.gz$", "reg-t1-mask"),
        (r"_fsT1ToT1w\.(mat|dat)$", "reg-fs-t1-to-t1w"),
        (r"_(epiMeanAffineToT1\.mat|epi_mean_nodc_t1_affine\.nii\.gz)$", "reg-rigid"),
        (r"_[A-Za-z]+2t1\.(dat|mat)(\.[^/]+)?$", "reg-bbr"),
        (r"_[A-Za-z]+2t1w\.mat$", "reg-ref-to-t1w"),
        (r"_[A-Za-z]+_in_t1_affine\.nii\.gz$", "reg-ref-in-t1-affine"),
        (r"_[A-Za-z]+_in_t1_linear\.nii\.gz$", "reg-ref-in-t1-linear"),
        (r"_[A-Za-z]+_in_t1_base_n4\.nii\.gz$", "reg-ref-in-t1-base-n4"),
        (r"_[A-Za-z]+_in_t1_refine_n4\.nii\.gz$", "reg-ref-in-t1-refine-n4"),
        (r"_SyNAffine_warp\.nii\.gz$", "reg-syn-affine-warp"),
        (r"_SyNBoldAff_itk_warp\.nii\.gz$", "reg-syn-itk-warp"),
        (r"_SyNBoldAff_fnirt_warp\.nii\.gz$", "reg-syn-fnirt-warp"),
        (r"_SyNBoldAffBase_warp\.nii\.gz$", "reg-syn-base-warp"),
        (r"_SyNBoldAffRefine_fnirt_warp\.nii\.gz$", "reg-syn-refine-fnirt-warp"),
        (r"_[A-Za-z]+ToT1wBase_warp\.nii\.gz$", "reg-ref-to-t1w-base-warp"),
        (r"_[A-Za-z]+ToT1wRefined_warp\.nii\.gz$", "reg-ref-to-t1w-refined-warp"),
        (r"_space-T1w_desc-preproc_bold\.nii(\.gz)?$", "resample-t1w"),
        (r"_space-MNI152NLin2009cAsym_desc-preproc_bold\.nii(\.gz)?$", "resample-mni"),
    )
)


def registration_key(name: str) -> str:
    """Return the step key of a registration file named ``name``.

    Raise KeyError for a name without a registered key, so a new
    registration file must choose its step directory explicitly.
    """
    for pattern, key in _REGISTRATION_KEYS:
        if pattern.search(name):
            return key
    raise KeyError(f"No registration step directory for {name!r}")


_ICA_SPACES = {"T1w": "t1w", "MNI152NLin2009cAsym": "mni"}
_ICA_KEYS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern), key)
    for pattern, key in (
        (r"^epi_support_bet(_mask)?\.nii\.gz$", "bet"),
        (r"^regression_mask\.nii\.gz$", "regression-mask"),
        (r"^melodic_mask\.nii\.gz$", "melodic-mask"),
        (r"^melodic_input_smooth6mm\.nii\.gz$", "melodic-input"),
        (r"^[a-z_]+_policy\.json$", "policy"),
        (r"^anat/t1_to_mni_itk_warp\.nii\.gz$", "t1-to-mni-itk"),
        (r"^anat/t1_to_mni_warp\.nii\.gz$", "t1-to-mni"),
        (r"^epi_in_t1_identity\.mat$", "identity"),
        (r"^cicada/motion_metrics\.tsv$", "cicada-metrics"),
        (r"^[^/]+_desc-[A-Za-z]+_bold\.nii(\.gz)?$", "install"),
        (r"^[^/]+_desc-[A-Za-z]+_mean\.nii\.gz$", "mean"),
    )
)
_ICA_PATH = re.compile(r"^ica_(aroma|cicada)/space-(T1w|MNI152NLin2009cAsym)/(.+)$")


def _move_ica(relative: str) -> str | None:
    match = _ICA_PATH.match(relative)
    if match is None:
        return None
    classifier, space, rest = match.groups()
    prefix = f"ica-{classifier}-{_ICA_SPACES[space]}"
    if rest == "aroma":
        return f"{prefix}-{'melodic' if space == 'T1w' else 'regression'}"
    if rest in {"regression", "cicada"}:
        return f"{prefix}-{'cicada-classification' if rest == 'cicada' else rest}"
    if rest.startswith("aroma/"):
        # The T1w ICA step estimates and denoises; other spaces only regress.
        key = "melodic" if space == "T1w" else "regression"
        return f"{prefix}-{key}/{rest.removeprefix('aroma/')}"
    if rest.startswith("cicada/"):
        if rest == "cicada/motion_metrics.tsv":
            return f"{prefix}-cicada-metrics/motion_metrics.tsv"
        return f"{prefix}-cicada-classification/{rest.removeprefix('cicada/')}"
    if rest.startswith("regression/"):
        return f"{prefix}-regression/{rest.removeprefix('regression/')}"
    for pattern, key in _ICA_KEYS:
        if pattern.match(rest):
            return f"{prefix}-{key}/{rest.rsplit('/', 1)[-1]}"
    return None


def move(relative: str) -> str:
    """Return the current path of an older-layout path below the run work directory."""
    moved_ica = _move_ica(relative)
    if moved_ica is not None:
        return moved_ica
    for pattern, replacement in _MOVES:
        moved, count = pattern.subn(replacement, relative)
        if count:
            return moved
    parts = relative.split("/")
    if len(parts) == 2 and parts[0] == "reg":
        try:
            return f"{registration_key(parts[1])}/{parts[1]}"
        except KeyError:
            return relative
    return relative
