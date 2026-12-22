"""Semantic output contract for individualized-network derivatives."""

from __future__ import annotations

from collections.abc import Mapping

from nro.engine.artifact_metadata import validate_metadata_fields
from nro.engine.cifti import INDEXED_CIFTI_SCHEMA

NETWORK_LABEL_METADATA_FIELDS = {
    "method": "string",
    "assignment": {"kind": "string", "default": "independent"},
    "candidates_per_reference": "integer",
    "references": "string_list",
    "reference_digests": {"kind": "mapping", "default": {}},
    "labeling_references": {"kind": "integer", "default": 1},
    "map_names": "string_list",
}

NETWORK_MANIFEST_FIELDS = {
    "domain": "string",
    "space": "nullable_string",
    "smoothing_fwhm_mm": "integer",
    "connectivity_source": "string",
    "source_representation": "string",
    "source_manifest": "string",
    "source_features": "string",
    "feature_reduction": "nullable_mapping",
    "n_source_locations": "integer",
    "n_spatial_nodes": "integer",
    "n_surface_vertices": "nullable_number",
    "hemisphere_vertex_counts": "list",
    "n_active_vertices": "nullable_number",
    "n_gray_matter_voxels": "nullable_number",
    "n_microparcels": "nullable_number",
    "n_edges": "nullable_number",
    "parcellation_strategy": "string",
    "reference_run": "nullable_number",
    "n_reference_networks": "integer",
    "source_surfaces": "string_list",
    "anatomical_labeling_provenance": "nullable_mapping",
    "outputs": "mapping",
    "outputs.membership": "string",
    "outputs.membership_metadata": "string",
    "outputs.network_labels": "string",
    "outputs.network_labels_metadata": "string",
    "config": "mapping",
    "configuration_fingerprint": "nullable_string",
    "interpretation": "string",
    "output_metadata_contract": "mapping",
}


def networks_output_contract() -> dict[str, object]:
    """Return the required public metadata schema for substantive freshness comparison."""
    return {
        "layout": "subject-networks-v6",
        "map_index_metadata": INDEXED_CIFTI_SCHEMA,
        "publication_manifest_fields": dict(NETWORK_MANIFEST_FIELDS),
        "label_metadata_fields": dict(NETWORK_LABEL_METADATA_FIELDS),
    }


def validate_network_label_metadata(document: Mapping[str, object]) -> None:
    """Validate required metadata field types and structure; reject an incomplete publication contract."""
    validate_metadata_fields(
        document,
        NETWORK_LABEL_METADATA_FIELDS,
        label="Network label metadata",
    )


def validate_network_manifest(document: Mapping[str, object]) -> None:
    """Validate required metadata field types and structure; reject an incomplete publication contract."""
    validate_metadata_fields(
        document,
        NETWORK_MANIFEST_FIELDS,
        label="Networks publication manifest",
    )
    source = document["connectivity_source"]
    if source not in {"microparcellation", "dynconn"}:
        raise ValueError(f"Unsupported networks connectivity source: {source}")
    if source == "microparcellation":
        if document["n_microparcels"] is None or document["n_edges"] is None:
            raise ValueError("Microparcellation-backed networks require parcel and edge counts")
    elif document["n_microparcels"] is not None or document["n_edges"] is not None:
        raise ValueError("Dynconn-backed networks cannot report microparcel graph counts")
    strategy = document["parcellation_strategy"]
    if source == "dynconn" and strategy == "oslom":
        raise ValueError("OSLOM requires microparcellation-backed networks")
    if (strategy == "oslom") != (document["feature_reduction"] is None):
        raise ValueError("Networks feature-reduction metadata differs from its estimator")


def network_output_paths(subject_root, participant: str, space: str, smoothing: int) -> dict:
    """Return one participant's network outputs for a space and smoothing target.

    ``subject_root`` is the ``sub-ID`` directory under the networks derivative root.
    """
    from nro.engine.targets import target_output_names

    from .paths import fixed_output_paths

    _, prefix = target_output_names(f"sub-{participant.removeprefix('sub-')}", space, smoothing)
    return fixed_output_paths(subject_root, prefix)
