"""Map the older flat microparcellation WORK layout to per-step work directories.

Microparcellation once wrote every intermediate directly into the work
directory. Each step now writes into its own directory, named by step key.
``move`` maps a path relative to the work directory under the flat layout to
its current path, so saved runner contracts keep matching after the move.
"""

from __future__ import annotations

import re

_KEYS = {
    "initialized.complete": "initialize",
    "module-config.json": "configuration",
    "volume_cifti_format.txt": "volume-cifti-format",
}
_PASS = re.compile(r"^pass-(\d{2})_(edge_correlations\.npz|labels\.npy)$")


def move(relative: str) -> str:
    """Return the current path of a flat-layout path below the work directory."""
    key = _KEYS.get(relative)
    if key is not None:
        return f"{key}/{relative}"
    checkpoint = _PASS.match(relative)
    if checkpoint is not None:
        kind = "correlations" if checkpoint.group(2).startswith("edge") else "labels"
        return f"pass-{checkpoint.group(1)}-{kind}/{relative}"
    return relative
