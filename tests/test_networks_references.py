"""Packaged network-labeling references: selection, contract identity, and provenance."""

from pathlib import Path

import pytest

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


def test_packaged_default_selects_every_reference():
    values = ConfigStore().load_configuration("networks", "main").values
    assert values["labeling"]["references"] == list(REFERENCE_IDENTIFIERS)
    assert LabelingConfig().references == REFERENCE_IDENTIFIERS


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
    digests = reference_digests(("lana", "aud"))
    assert list(digests) == ["lana", "aud"]
    assert all(len(value) == 64 for value in digests.values())
    assert len(reference_paths()) == len(REFERENCE_IDENTIFIERS)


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


def test_networks_before_reference_versioning_match_current_contracts():
    current_configuration = ConfigStore().load_configuration("networks", "main").values
    historical_configuration = {
        **current_configuration,
        "labeling": {
            key: value
            for key, value in current_configuration["labeling"].items()
            if key != "references"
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
    assert historical == fresh
    assert historical["inputs"] == [BIDS_INPUT]
    assert historical_values == fresh_values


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
