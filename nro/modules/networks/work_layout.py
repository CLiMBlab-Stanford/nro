"""Map the older flat networks WORK layout to per-step work directories.

Networks once wrote every intermediate directly into the work directory. Each
step now writes into its own directory, named by step key. ``move`` maps a
path relative to the work directory under the flat layout to its current path,
so saved runner contracts keep matching after the move.
"""

from __future__ import annotations

import re

_SUFFIX_KEYS: tuple[tuple[str, str], ...] = (
    ("_validated_config.json", "configuration"),
    ("_adjacency.npz", "inputs"),
    ("_features.npy", "inputs"),
    ("_feature_reduction.json", "inputs"),
    ("_spatial_reference.dscalar.nii", "inputs"),
    ("_input_state.npz", "inputs"),
    ("_network_validation.json", "input-validation"),
    ("_network_membership.npz", "membership"),
    ("_clustering_evaluation.json", "membership"),
    ("_oslom_assignments.json", "membership"),
    ("_network_labels.json", "labels"),
    ("_graph.dat", "oslom-graph"),
    ("_oslom_executable.txt", "oslom-executable"),
    ("_leiden_hint.dat", "oslom-initialization"),
)
_FIXED = {
    "initialized.complete": "initialize/initialized.complete",
    "oslom_initialization.complete": "oslom-initialization/oslom_initialization.complete",
}
_OSLOM_RUN = re.compile(r"^oslom_runs/run_(\d{3})(/.*)?$")


def move(relative: str) -> str:
    """Return the current path of a flat-layout path below the work directory."""
    if relative in _FIXED:
        return _FIXED[relative]
    run = _OSLOM_RUN.match(relative)
    if run is not None:
        return f"oslom-run-{run.group(1)}{run.group(2) or ''}"
    if "/" not in relative:
        for suffix, key in _SUFFIX_KEYS:
            if relative.endswith(suffix):
                return f"{key}/{relative}"
    return relative
