"""Name anatomical step directories and map the older WORK layout to them.

Anatomical steps once shared directories such as ``subject_reference`` and
``surface_export``, and session staging wrote into ``<session>/anat/
session_level``. Each step now writes into its own directory below the
participant's work directory, named by step key. The key functions here name
those directories from the files a step writes, so ``move`` and the graph
builders agree. ``move`` maps a path relative to the participant's work
directory under the older layout to its current path, so saved runner
contracts keep matching after the move.

Alternative producers of one file, which different configurations select,
share its key: ``reference-mask``, for example, holds the subject mask
whether brain extraction, binarization, or T2w support writes it.
"""

from __future__ import annotations

import re

_ROOT_KEYS = {
    "initialized.complete": "initialize",
    "configuration.json": "configuration",
    "dependencies.complete": "dependencies",
}
_REFERENCE_KEYS = (
    (re.compile(r"_desc-selected_T1w\.nii\.gz$"), "reference-t1w"),
    (re.compile(r"_desc-selectedRaw_T1w\.nii\.gz$"), "reference-t1w-raw"),
    (
        re.compile(r"_desc-selectedBias(Corrected|Field)_T1w\.nii\.gz$"),
        "reference-t1w-bias-correction",
    ),
    (re.compile(r"_desc-selected(T1w|T2w)_mask\.nii\.gz$"), "reference-mask"),
    (re.compile(r"_desc-selectedPreN4Brain_T1w\.nii\.gz$"), "reference-mask"),
    (re.compile(r"_desc-selected_T2w\.nii\.gz$"), "reference-t2w"),
    (re.compile(r"_desc-synthetic_T1w\.nii\.gz$"), "reference-synthetic-t1w"),
    (re.compile(r"_desc-synthsrInput_T1w\.nii\.gz$"), "reference-synthsr-input"),
)
_POSE_KEYS = (
    (re.compile(r"_0GenericAffine\.mat$"), "pose-registration"),
    (re.compile(r"_space-[^_]+_reference\.nii\.gz$"), "pose-reference"),
    (re.compile(r"_space-[^_]+_desc-brain_mask\.nii\.gz$"), "pose-brain-mask"),
    (re.compile(r"_space-[^_]+_desc-resampled_[^_]+\.nii\.gz$"), "pose-resampled"),
)
_MASK = re.compile(r"_desc-([A-Za-z0-9]+)_mask_(fs|scaffold)\.nii\.gz$")
_SUBJECT_PREFIX = re.compile(r"^sub-[^_]+_(?:space-[^_]+_)?")
_SESSION_DESC = re.compile(r"_desc-(preN4Brain|preproc|biasField)_[^_]+\.nii\.gz$")
_SESSION_STAGES = {"preN4Brain": "brain-extraction", "preproc": "n4", "biasField": "n4"}
_SESSION_LEVEL = re.compile(r"^ses-[^/]+/(?:anat/)?session_level/(.+)$")
_HEMISPHERE_COPY = re.compile(r"^[lr]h\.")
_STAGING_SUFFIX = ".tmp.nii.gz"
_POSE_PREFIX = re.compile(r"^sub-[^_/]+_$")
_SURFACE_PREFIXES = (("scanner_", "surface-conversion"), ("affined_", "surface-affine"))
_SURFACE_SUBDIRECTORIES = {"lesion_scaffold": "scaffold", "metric_conversion": "metric-conversion"}


def _match(rules, name: str, kind: str) -> str:
    for pattern, key in rules:
        if pattern.search(name):
            return key
    raise ValueError(f"No {kind} step key for {name}")


def reference_key(name: str) -> str:
    """Return the key of the subject-reference step that writes ``name``."""
    return _match(_REFERENCE_KEYS, name, "subject-reference")


def pose_key(name: str) -> str:
    """Return the key of the pose-normalization step that writes ``name``."""
    return _match(_POSE_KEYS, name, "pose-normalization")


def mask_key(name: str) -> str:
    """Return the key of the step that writes the FreeSurfer-derived mask ``name``."""
    match = _MASK.search(name)
    if match is None:
        raise ValueError(f"No mask step key for {name}")
    return f"mask-{match.group(1)}-{match.group(2)}"


def _surface_tag(name: str) -> str:
    # A conversion command first writes a FreeSurfer-style ``lh.``/``rh.`` copy.
    stem = _SUBJECT_PREFIX.sub("", _HEMISPHERE_COPY.sub("", name).split(".", 1)[0])
    return stem.replace("_", "-")


def surface_key(name: str, *, kind: str = "") -> str:
    """Return the key of the surface-export step that writes ``name``.

    ``kind`` is ``"scaffold"`` for lesion-scaffold files and
    ``"metric-conversion"`` for converted metrics. Otherwise a ``scanner_`` or
    ``affined_`` name prefix selects the conversion or affine step.
    """
    if kind:
        return f"{kind}-{_surface_tag(name)}"
    for prefix, stage in _SURFACE_PREFIXES:
        if name.startswith(prefix):
            return f"{stage}-{_surface_tag(name.removeprefix(prefix))}"
    if name.endswith("_fs_t1_ref.nii.gz"):
        return "fs-t1-reference"
    raise ValueError(f"No surface-export step key for {name}")


def session_key(name: str, *, gradient_unwarping: bool = False) -> str:
    """Return the key of the session step that writes ``name``.

    A staged image keeps its source name; brain extraction and N4 append a
    ``desc`` entity. Gradient unwarping writes the corrected image, its warp,
    and its metadata under the staged image's stem.
    """
    stem = name.removesuffix(".nii.gz").removesuffix(".nii").removesuffix(".json")
    if gradient_unwarping:
        return f"gradient-unwarping-{stem.removesuffix('_warp')}"
    match = _SESSION_DESC.search(name)
    if match is None:
        return f"stage-{stem}"
    return f"{_SESSION_STAGES[match.group(1)]}-{name[: match.start()]}"


def _legacy_key(relative: str) -> str | None:
    session = _SESSION_LEVEL.match(relative)
    if session is not None:
        rest = session.group(1)
        if rest.startswith("gradient_unwarping/") and rest.count("/") == 1:
            return session_key(rest.split("/", 1)[1], gradient_unwarping=True)
        return None if "/" in rest else session_key(rest.removesuffix(_STAGING_SUFFIX))
    if "/" not in relative:
        return _ROOT_KEYS.get(relative)
    directory, name = relative.split("/", 1)
    if directory == "surface_export" and "/" in name:
        subdirectory, name = name.split("/", 1)
        kind = _SURFACE_SUBDIRECTORIES.get(subdirectory)
        return None if kind is None or "/" in name else surface_key(name, kind=kind)
    if "/" in name:
        return None
    if directory == "pose_normalization" and _POSE_PREFIX.match(name):
        # The registration command names its outputs by this prefix.
        return "pose-registration"
    # Brain extraction stages each output under a ``.tmp.nii.gz`` name.
    name = name.removesuffix(_STAGING_SUFFIX)
    try:
        if directory == "subject_reference":
            return reference_key(name)
        if directory == "pose_normalization":
            return pose_key(name)
        if directory in {"core_masks", "subcortical_masks"}:
            return mask_key(name)
        if directory == "surface_export":
            return surface_key(name)
    except ValueError:
        return None
    return None


def move(relative: str) -> str:
    """Return the current path of an older-layout path below the work directory."""
    key = _legacy_key(relative)
    return relative if key is None else f"{key}/{relative.rsplit('/', 1)[-1]}"
