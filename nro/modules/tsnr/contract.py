"""Semantic output contract for temporal signal-to-noise artifacts."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from nro.engine.artifact_metadata import validate_metadata_fields
from nro.engine.bids import parse_bids_entities
from nro.engine.targets import is_surface_space, smoothing_entity_value

HEMISPHERES = ("L", "R")

TSNR_MANIFEST_FIELDS = {
    "participant": "string",
    "domain": "string",
    "space": "string",
    "smoothing_fwhm_mm": "integer",
    "runs": "list",
    "run_summaries": "mapping",
    "subject": "mapping",
    "outputs": "list",
    "config": "mapping",
    "output_metadata_contract": "mapping",
}


def work_item_prefix(participant: str, space: str, smoothing_mm: int) -> str:
    """Return the filename prefix shared by every output of one work item."""
    participant = participant.removeprefix("sub-")
    return f"sub-{participant}_space-{space}_smoothing-{smoothing_entity_value(smoothing_mm)}"


def run_label(run_stem: str) -> str:
    """Return the session, task, acquisition, and run entities that name a run node."""
    entities = parse_bids_entities(run_stem)
    return "_".join(f"{key}-{value}" for key, value in entities.items() if key != "sub")


def _maps(base: str, directory: Path, space: str) -> dict[str, Path]:
    if is_surface_space(space):
        return {
            f"tsnr_{hemi}": directory / f"{base}_hemi-{hemi}_stat-tsnr.shape.gii"
            for hemi in HEMISPHERES
        }
    return {"tsnr": directory / f"{base}_stat-tsnr.nii.gz"}


def run_output_paths(directory: Path, prefix: str, run_stem: str, space: str) -> dict[str, Path]:
    """Return the tSNR maps and summary sidecar of one run node."""
    base = f"{prefix}_node-run_{run_label(run_stem)}"
    return {
        **_maps(base, Path(directory), space),
        "summary": Path(directory) / f"{base}_stat-tsnr.json",
    }


def tsnr_output_paths(directory: Path, prefix: str, space: str) -> dict[str, Path]:
    """Return the subject-node maps, manifest, and publication index of one target."""
    directory = Path(directory)
    base = f"{prefix}_node-subject"
    return {
        **_maps(base, directory, space),
        "manifest": directory / f"{prefix}_desc-tsnr_manifest.yaml",
        "index": directory / f"{prefix}_desc-tsnrIndex_manifest.json",
    }


def tsnr_output_contract() -> dict[str, object]:
    """Return the public layout and required manifest fields."""
    return {
        "layout": "subject-tsnr-v1",
        "publication_manifest_fields": dict(TSNR_MANIFEST_FIELDS),
    }


def validate_tsnr_manifest(document: Mapping[str, object]) -> None:
    """Reject a manifest that omits required public metadata."""
    validate_metadata_fields(document, TSNR_MANIFEST_FIELDS, label="Temporal SNR manifest")
