"""Map the older flat contrasts WORK layout to per-step work directories.

Contrasts once wrote each smoothed image directly into the work item's
directory. Each smoothing step now writes into its own directory, named
``smooth-`` and the image's stem. ``move`` maps a path relative to the work
item's directory under the flat layout to its current path, so saved runner
contracts keep matching after the move.
"""

from __future__ import annotations


def smoothing_key(name: str) -> str:
    """Return the step key of the step that smooths the image named ``name``."""
    return "smooth-" + name.split(".", 1)[0]


def move(relative: str) -> str:
    """Return the current path of a flat-layout path below the work directory."""
    if "/" in relative or not relative.endswith((".nii", ".nii.gz", ".func.gii")):
        return relative
    return f"{smoothing_key(relative)}/{relative}"
