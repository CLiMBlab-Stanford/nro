"""Output layout and manifest contract for fROI artifacts."""

from __future__ import annotations

import re
from pathlib import Path

FROI_MANIFEST_FIELDS = {
    "froi": "string",
    "definition": "mapping",
    "space": "string",
    "smoothing_fwhm_mm": "integer",
    "participants": "list",
    "omissions": "list",
    "outputs": "mapping",
    "output_metadata_contract": "mapping",
}
DATASET_NODE = "dataset"
"""Directory and filename level for group outputs, after the BIDS Stats Models level."""


def froi_label(identifier: str) -> str:
    """Return the ``froi-`` entity value for an ANALYSIS/VARIANT definition ID."""
    first, *rest = re.split(r"[-/]", identifier)
    return first + "".join(part[:1].upper() + part[1:] for part in rest)


def subject_prefix(participant: str, identifier: str, space: str, smoothing: int) -> str:
    """Return the filename prefix of one participant's fROI work item."""
    return (
        f"sub-{participant.removeprefix('sub-')}_froi-{froi_label(identifier)}"
        f"_space-{space}_smoothing-{smoothing}mm"
    )


def dataset_prefix(identifier: str, space: str, smoothing: int) -> str:
    """Return the filename prefix of one group fROI work item."""
    return (
        f"froi-{froi_label(identifier)}_node-{DATASET_NODE}_space-{space}_smoothing-{smoothing}mm"
    )


def subject_output_paths(root: Path, prefix: str) -> dict[str, Path]:
    """Return the fixed outputs of one participant's fROI work item."""
    directory = Path(root)
    return {
        "values": directory / f"{prefix}_desc-values_table.tsv",
        "manifest": directory / f"{prefix}_desc-froi_manifest.json",
    }


def dataset_output_paths(root: Path, prefix: str) -> dict[str, Path]:
    """Return the fixed outputs of one group fROI work item."""
    directory = Path(root)
    return {
        "values": directory / f"{prefix}_desc-values_table.tsv",
        "statistics": directory / f"{prefix}_desc-stats_table.tsv",
        "manifest": directory / f"{prefix}_desc-froi_manifest.json",
    }


def froi_output_contract() -> dict[str, object]:
    """Return the public layout and required manifest fields."""
    return {
        "layout": "froi-v1",
        "dataset_node": DATASET_NODE,
        "publication_manifest_fields": dict(FROI_MANIFEST_FIELDS),
    }
