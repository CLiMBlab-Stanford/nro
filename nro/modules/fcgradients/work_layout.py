"""Map the older fcgradients WORK layout to per-step work directories.

Gradients once wrote intermediates directly into the work directory or into a
shared ``fsLR32k`` directory. Each step now writes into its own directory,
named by step key. ``move`` maps a path relative to the work directory under
the older layout to its current path, so saved runner contracts keep matching
after the move.
"""

from __future__ import annotations

_FIXED = {
    "initialized.complete": "initialize",
    "workbench-version.txt": "workbench-version",
    "gray-matter.dtseries.nii": "volume-series",
    "gray-matter-mask.nii.gz": "volume-series",
    "gray-matter-label.nii.gz": "volume-series",
    "gray-matter-label.txt": "volume-series",
    "fsLR32k/den-32k_desc-dynamicConnectivity_bold.dtseries.nii": "mesh-series",
    "fsLR32k/den-32k_desc-fcGradient_stat.dscalar.nii": "mesh-gradient",
}
_MESH_SUFFIXES = (
    ("_den-32k_midthickness.surf.gii", "mesh-midthickness"),
    ("_desc-targetValid_mask.shape.gii", "mesh-series"),
    ("_den-32k_desc-valid_mask.shape.gii", "mesh-series"),
)


def move(relative: str) -> str:
    """Return the current path of an older-layout path below the work directory."""
    key = _FIXED.get(relative)
    if key is not None:
        return f"{key}/{relative.rsplit('/', 1)[-1]}"
    if relative.startswith("fsLR32k/hemi-") and relative.count("/") == 1:
        for suffix, key in _MESH_SUFFIXES:
            if relative.endswith(suffix):
                return f"{key}/{relative.split('/', 1)[1]}"
    return relative
