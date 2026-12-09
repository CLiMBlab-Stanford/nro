"""Map the older flat cleaning WORK layout to per-step work directories.

Cleaning once wrote every intermediate of a run, space, and smoothing
directly into one work directory. Each step now writes into its own
directory, named by step key. ``move`` maps a path relative to the work
directory under the flat layout to its current path, so saved runner
contracts keep matching after the move.
"""

from __future__ import annotations

import re

_FIXED = {
    "initialized.complete": "initialize",
    "configuration.json": "configuration",
    "selected_confounds.tsv": "confounds",
    "task_regressors.tsv": "confounds",
    "selected_confounds.json": "confounds",
    "outlier_confounds.tsv": "confounds",
}
_SPACE = re.compile(r"_space-([A-Za-z0-9]+)_")
_HEMI = re.compile(r"_hemi-([LR])_")


def _hemisphere_key(stage: str, name: str) -> str:
    hemi = _HEMI.search(name)
    return stage if hemi is None else f"{stage}-hemi-{hemi.group(1)}"


def gray_matter_mask_key(name: str) -> str:
    """Return the step key of the step that writes the gray-matter mask ``name``."""
    space = _SPACE.search(name)
    if space is None:
        raise ValueError(f"Gray-matter mask has no space entity: {name}")
    return f"gray-matter-mask-{space.group(1)}"


def smoothing_key(name: str) -> str:
    """Return the step key of the step that writes the smoothed input ``name``."""
    return _hemisphere_key("smooth", name)


def quality_key(name: str) -> str:
    """Return the step key of the cleaning step that writes the QC summary ``name``."""
    return _hemisphere_key("quality", name)


def move(relative: str) -> str:
    """Return the current path of a flat-layout path below the work directory."""
    if "/" in relative:
        return relative
    key = _FIXED.get(relative)
    if key is None:
        if relative.endswith(".quality.json"):
            key = quality_key(relative)
        elif "_desc-smoothedPreClean_" in relative:
            key = smoothing_key(relative)
        elif "_desc-grayMatterMask_" in relative and _SPACE.search(relative):
            key = gray_matter_mask_key(relative)
        else:
            return relative
    return f"{key}/{relative}"
