"""Packaged network-labeling references: selection, contract identity, and provenance."""

from pathlib import Path

import numpy as np
import pytest

from nro.definitions.network_references import (
    DEFAULT_REFERENCE_IDENTIFIERS,
    SURFACE_REFERENCE_IDENTIFIERS,
    VERSION_1_REFERENCE_IDENTIFIERS,
)
from nro.definitions.store import ConfigStore
from nro.engine.references import (
    PACKAGE_ROOT,
    ReferenceRoots,
    omit_private_path_values,
    portable_path,
    resolve_reference,
)
from nro.modules.networks.config import LabelingConfig
from nro.modules.networks.references import (
    LABELING_REFERENCES_VERSION,
    REFERENCE_IDENTIFIERS,
    reference_atlases,
    reference_digests,
    reference_paths,
    surface_reference_maps,
)
from nro.orchestration.catalog import module_descriptor
from nro.orchestration.contract_migrations import (
    current_contract_schema,
    migrate_contract,
    retired_input,
)

BIDS_INPUT = "/data/BIDS/proj/derivatives/nro/anat/main/sub-01/sub-01_desc-anat_manifest.yaml"
CACHED_ATLAS = (
    "/site/.nro/shared/cache/implementations/"
    "218bb66f1e06458175c2a6d4b326d195a341f2e89890f8c08f255c5b6f305919/"
    "nro/modules/networks/resources/DU15_AUD.nii.gz"
)
CHECKOUT_ATLAS = "/home/user/nro/nro/modules/networks/resources/LanA_n806.nii"


def test_packaged_default_selects_the_empirical_maps_one_to_one():
    values = ConfigStore().load_configuration("networks", "main").values
    assert values["labeling"]["references"] == list(DEFAULT_REFERENCE_IDENTIFIERS)
    assert values["labeling"]["assignment"] == "one_to_one"
    assert LabelingConfig().references == SURFACE_REFERENCE_IDENTIFIERS
    assert "lana" in REFERENCE_IDENTIFIERS and "lana" not in DEFAULT_REFERENCE_IDENTIFIERS


def test_surface_atlas_holds_every_empirical_map_on_fsaverage6():
    maps = surface_reference_maps(("lang", "dnb"))
    assert list(maps) == ["lang", "dnb"]
    for hemispheres in maps.values():
        for values in hemispheres.values():
            assert values.shape == (40962,)
            assert 0 < int((~np.isfinite(values)).sum()) < 40962 // 4
    with pytest.raises(ValueError, match="Only surface references"):
        surface_reference_maps(("lana",))


def test_selection_keeps_order_and_rejects_unknown_or_repeated_references():
    assert [atlas.identifier for atlas in reference_atlases(("lang", "lana"))] == [
        "lang",
        "lana",
    ]
    with pytest.raises(ValueError, match="Unknown network-labeling reference"):
        reference_atlases(("lang", "nope"))
    with pytest.raises(ValueError, match="must not repeat"):
        reference_atlases(("lang", "lang"))


def test_digests_identify_installed_files_by_reference_identifier():
    digests = reference_digests(("lana", "aud", "du15_aud", "lang"))
    assert list(digests) == ["lana", "aud", "du15_aud", "lang"]
    assert all(len(value) == 64 for value in digests.values())
    assert digests["aud"] == digests["lang"] != digests["du15_aud"]
    # The empirical maps share two metric files and their build record.
    assert len(reference_paths()) == 3
    assert len(reference_paths(REFERENCE_IDENTIFIERS)) == 3 + 16


def test_only_packaged_reference_paths_are_retired_inputs():
    assert retired_input("networks", CACHED_ATLAS)
    assert retired_input("networks", CHECKOUT_ATLAS)
    assert not retired_input("networks", BIDS_INPUT)
    assert not retired_input("dynconn", CACHED_ATLAS)


def _contract(schema, inputs, processing):
    return {
        "contract_schema": schema,
        "module": "networks",
        "configuration": "fingerprint",
        "entities": {"smoothing": "2", "space": "fsnative"},
        "dependencies": ["a", "b"],
        "inputs": inputs,
        "output": {"root": "out"},
        "processing": processing,
    }


def test_networks_before_reference_versioning_record_the_du15_maps_and_go_stale():
    current_configuration = ConfigStore().load_configuration("networks", "main").values
    historical_configuration = {
        **current_configuration,
        "labeling": {
            key: value
            for key, value in current_configuration["labeling"].items()
            if key not in {"references", "assignment"}
        },
    }
    output_metadata = module_descriptor("networks").processing_contract()["output_metadata"]
    historical, historical_values = migrate_contract(
        _contract(
            4, [BIDS_INPUT, CACHED_ATLAS, CHECKOUT_ATLAS], {"output_metadata": output_metadata}
        ),
        historical_configuration,
    )
    fresh, fresh_values = migrate_contract(
        _contract(
            current_contract_schema("networks"),
            [BIDS_INPUT],
            {
                "output_metadata": output_metadata,
                "labeling_references": LABELING_REFERENCES_VERSION,
            },
        ),
        current_configuration,
    )
    assert historical["inputs"] == [BIDS_INPUT]
    assert historical["processing"]["labeling_references"] == 1
    assert historical_values["labeling"]["references"] == list(
        VERSION_1_REFERENCE_IDENTIFIERS.values()
    )
    assert historical_values["labeling"]["assignment"] == "independent"
    assert historical != fresh
    assert historical_values != fresh_values


def test_version_1_selections_keep_naming_the_maps_they_used():
    configuration = ConfigStore().load_configuration("networks", "main").values
    recorded = {
        **configuration,
        "labeling": {
            "enabled": True,
            "candidates_per_reference": 3,
            "references": ["lana", "lang"],
        },
    }
    output_metadata = module_descriptor("networks").processing_contract()["output_metadata"]
    _contract_view, values = migrate_contract(
        _contract(
            current_contract_schema("networks") - 1,
            [BIDS_INPUT],
            {"output_metadata": output_metadata, "labeling_references": 1},
        ),
        recorded,
    )
    assert values["labeling"]["references"] == ["lana", "du15_lang"]
    assert values["labeling"]["assignment"] == "independent"


def test_current_networks_contract_records_the_reference_version():
    processing = module_descriptor("networks").processing_contract()
    assert processing["labeling_references"] == LABELING_REFERENCES_VERSION


def test_packaged_resources_have_portable_public_references(tmp_path: Path):
    roots = ReferenceRoots.for_project(
        tmp_path / "project",
        site_roots={"registry": PACKAGE_ROOT.parent, "package": PACKAGE_ROOT},
    )
    atlas = reference_paths(("lana",))[0]
    uri = portable_path(atlas, roots, public=True)
    assert uri == "nro-site:package:modules/networks/resources/LanA_n806.nii"
    assert resolve_reference(uri, roots) == atlas
    assert omit_private_path_values({"atlas": str(atlas)}, roots) == {"atlas": str(atlas)}


def test_scientific_contracts_drop_packaged_reference_sources():
    """Scientific contracts record direct inputs as sources; 0.54.2 matched only paths."""
    output_metadata = module_descriptor("networks").processing_contract()["output_metadata"]
    contract = _contract(
        4,
        [{"source": BIDS_INPUT}, {"source": CACHED_ATLAS}, {"source": CHECKOUT_ATLAS}],
        {"output_metadata": output_metadata},
    )
    migrated, _values = migrate_contract(contract, None)
    assert migrated["inputs"] == [{"source": BIDS_INPUT}]
    member = {"artifact": "parent", "member": "sub-01_desc-anat_manifest.yaml"}
    assert migrate_contract({**contract, "inputs": [member]}, None)[0]["inputs"] == [member]
