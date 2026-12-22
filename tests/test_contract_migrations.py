from __future__ import annotations

from copy import deepcopy

import pytest

from nro.definitions.store import ConfigStore, configuration_fingerprint
from nro.modules import MODULE_NAMES
from nro.modules.anat.lesion_policy import synthsr_scaffold_contract
from nro.orchestration.catalog import canonical_contract
from nro.orchestration.contract_migrations import (
    CHAINS,
    INDETERMINATE,
    AddField,
    AddFieldWhen,
    ContractMigration,
    ContractMigrationChain,
    FillFromInputs,
    MapValues,
    RemoveField,
    RenameField,
    current_contract_schema,
    migrate_contract,
)


def _anat_contract(*, version: int | None = None, lesion: bool | None = None) -> dict:
    source_markup = {"id": "main"}
    if lesion is not None:
        source_markup["lesion"] = lesion
    result = {
        "module": "anat",
        "configuration": "fingerprint",
        "processing": {"source_markup": source_markup},
    }
    if version is not None:
        result["contract_schema"] = version
    return result


def test_unversioned_anatomy_contract_records_historical_nonlesion_meaning() -> None:
    migrated, configuration = migrate_contract(_anat_contract(), {})

    assert configuration is not None
    assert configuration["lesion"]["masker_command"] is None
    assert "fastsurfer_image" not in configuration["lesion"]
    assert "use_gpu" not in configuration["lesion"]
    assert configuration["surface_reconstruction_engine"] == "freesurfer"
    assert migrated["contract_schema"] == current_contract_schema("anat") == 17
    assert configuration["t1w_fallback"] == "synthesize_from_t2w"
    assert migrated["processing"]["source_markup"]["lesion"] is False
    assert migrated["processing"]["source_markup"]["msmall"] == {"rest": []}


def test_anatomy_contract_records_historical_unmarked_selection_from_inputs() -> None:
    contract = _anat_contract(version=15)
    contract["processing"]["source_markup"].update(T1w=[], T2w=["/s/ses-b/anat/sub-1_T2w.nii"])
    contract["inputs"] = [
        {"source": "/s/ses-a/func/sub-1_ses-a_task-rest_bold.nii.gz"},
        {"source": "/s/ses-a/anat/sub-1_ses-a_T1w.nii.gz"},
        {"source": "/s/ses-b/anat/sub-1_ses-b_T2w.nii.gz"},
    ]

    migrated, configuration = migrate_contract(contract, {"selection_strategy": "first"})

    assert migrated["processing"]["source_markup"]["T1w"] == [
        "/s/ses-a/anat/sub-1_ses-a_T1w.nii.gz"
    ]
    assert migrated["processing"]["source_markup"]["T2w"] == ["/s/ses-b/anat/sub-1_T2w.nii"]
    assert configuration is not None and "selection_strategy" not in configuration


def test_fill_from_inputs_leaves_current_contracts_unchanged() -> None:
    operation = FillFromInputs("processing.paths", pattern=r"_T1w\.nii")
    document = {"inputs": ["/a_T1w.nii"], "processing": {"paths": []}}

    operation.apply_default(document)
    assert document["processing"]["paths"] == []
    operation.apply_historical(document)
    assert document["processing"]["paths"] == ["/a_T1w.nii"]


def test_current_anatomy_contract_uses_current_nonlesion_default() -> None:
    migrated, configuration = migrate_contract(_anat_contract(version=16), {})

    assert migrated["processing"]["source_markup"]["lesion"] is False
    assert configuration is not None
    assert configuration["surface_reconstruction_engine"] == "freesurfer"
    assert configuration["t1w_fallback"] == "synthesize_from_t2w"


@pytest.mark.parametrize(
    "module",
    # A newest migration that rewrites configuration changes the fingerprint on purpose.
    [module for module in MODULE_NAMES if not CHAINS[module].migrations[-1].configuration],
)
def test_runtime_reclassification_recomputes_recorded_configuration_fingerprint(
    module: str,
) -> None:
    current = ConfigStore().load_configuration(module, "main").values
    recorded = {
        "contract_schema": current_contract_schema(module) - 1,
        "module": module,
        "configuration": "runtime-sensitive-fingerprint",
        "processing": {},
    }

    migrated = canonical_contract(
        recorded,
        {
            "id": "main",
            "fingerprint": configuration_fingerprint(module, "main", current),
            "resolved": current,
        },
    )

    assert migrated["contract_schema"] == current_contract_schema(module)
    assert migrated["configuration"] == configuration_fingerprint(
        module, "main", current, scientific=True
    )


def test_synthsr_scaffold_migration_invalidates_only_lesion_anatomy() -> None:
    historical = _anat_contract(version=13, lesion=True)
    historical["processing"]["lesion_reconstruction"] = {
        "pipeline": "inpainting_surface_reconstruction_excision",
        "neurolit_version": "0.6.1",
        "neurolit_record": "https://doi.org/10.5281/zenodo.14510136",
        "neurolit_checkpoint_sha256": {"model_axial.pt": "digest"},
    }
    current = _anat_contract(version=14, lesion=True)
    current["processing"]["lesion_reconstruction"] = {
        "pipeline": "inpainting_surface_reconstruction_excision",
        "strategy": "whole_brain_synthesis_surface_reconstruction_excision",
        "scaffold_synthesis": synthsr_scaffold_contract(),
    }

    migrated_historical, historical_configuration = migrate_contract(historical, {})
    migrated_current, current_configuration = migrate_contract(current, {})
    migrated_ordinary_v13, _ = migrate_contract(_anat_contract(version=13, lesion=False))
    migrated_ordinary_v14, _ = migrate_contract(_anat_contract(version=14, lesion=False))

    assert migrated_historical != migrated_current
    assert (
        migrated_historical["processing"]["lesion_reconstruction"]["scaffold_synthesis"]["backend"]
        == "NeuroLIT"
    )
    assert (
        migrated_current["processing"]["lesion_reconstruction"]["scaffold_synthesis"]
        == synthsr_scaffold_contract()
    )
    assert (
        migrated_historical["processing"]["lesion_reconstruction"]["strategy"]
        == "mask_conditioned_inpainting_surface_reconstruction_excision"
    )
    assert migrated_ordinary_v13 == migrated_ordinary_v14
    assert historical_configuration == current_configuration
    assert "fastsurfer_image" not in current_configuration["lesion"]
    assert "use_gpu" not in current_configuration["lesion"]


def test_t2w_synthesis_contract_invalidates_historical_direct_t2w_anatomy() -> None:
    historical = _anat_contract(version=12)
    current = deepcopy(historical)
    current["contract_schema"] = 13
    current["processing"]["t1w_synthesis"] = {
        "backend": "FreeSurfer mri_synthsr",
        "source_contrast": "T2w",
    }

    migrated_historical, _ = migrate_contract(historical)
    migrated_current, _ = migrate_contract(current)

    assert "t1w_synthesis" not in migrated_historical["processing"]
    assert migrated_historical != migrated_current


def test_freesurfer_seed_fallback_is_compatible_with_prior_success() -> None:
    historical = _anat_contract(version=11)
    historical["processing"]["surface_reconstruction"] = {
        "backend": "FreeSurfer",
    }
    current = deepcopy(historical)
    current["contract_schema"] = 12
    current["processing"]["surface_reconstruction"]["random_seed_policy"] = {
        "primary": 1234,
        "topology_failure_fallbacks": [5678],
    }

    migrated_historical, _ = migrate_contract(historical)
    migrated_current, _ = migrate_contract(current)

    assert migrated_historical == migrated_current


def test_msmall_structural_input_migration_invalidates_only_msmall_anatomy() -> None:
    historical = _anat_contract(version=10)
    historical["processing"]["msmall"] = {"parameters": {}}
    current = deepcopy(historical)
    current["processing"]["msmall"]["structural_inputs"] = {
        "t1w": "pose_normalized_participant_reference",
        "t2w": "pose_normalized_registered_to_t1w",
    }

    migrated_historical, _ = migrate_contract(historical)
    migrated_current, _ = migrate_contract(current)
    ordinary, _ = migrate_contract(_anat_contract(version=10))

    assert migrated_historical != migrated_current
    assert migrated_historical["processing"]["msmall"]["structural_inputs"] == {
        "t1w": "selected_raw_source_images",
        "t2w": "selected_raw_source_images",
    }
    assert "msmall" not in ordinary["processing"]


def test_metric_structure_migration_invalidates_anatomy_without_metadata() -> None:
    historical = _anat_contract(version=7, lesion=False)
    historical["processing"]["output_metadata"] = {
        "publication_manifest_fields": {},
    }
    current = _anat_contract(version=8, lesion=False)
    current["processing"]["output_metadata"] = {
        "publication_manifest_fields": {},
        "surface_metric_structure": "hemisphere_specific",
    }

    migrated_historical, _ = migrate_contract(historical)
    migrated_current, _ = migrate_contract(current)

    assert migrated_historical != migrated_current
    assert (
        migrated_historical["processing"]["output_metadata"]["surface_metric_structure"]
        == "unspecified"
    )
    assert (
        migrated_current["processing"]["output_metadata"]["surface_metric_structure"]
        == "hemisphere_specific"
    )


def test_anatomy_configuration_migration_preserves_ordinary_scientific_identity() -> None:
    current = ConfigStore().load_configuration("anat", "main").values
    historical = {
        key: value
        for key, value in current.items()
        if key not in {"lesion", "msmall", "surface_reconstruction_engine"}
    }
    _, migrated = migrate_contract(_anat_contract(), historical)

    assert migrated is not None
    assert configuration_fingerprint(
        "anat", "main", migrated, scientific=True, complete_snapshot=True
    ) == configuration_fingerprint("anat", "main", current, scientific=True)
    assert migrated["surface_reconstruction_engine"] == "freesurfer"


def test_msmall_settings_do_not_change_ordinary_anatomy_lineage() -> None:
    current = ConfigStore().load_configuration("anat", "main").values
    revised = deepcopy(current)
    revised["msmall"]["fix_threshold"] = 20

    assert configuration_fingerprint("anat", "main", current, scientific=True) == (
        configuration_fingerprint("anat", "main", revised, scientific=True)
    )


def test_freesurfer_contract_survives_introduction_of_engine_selector() -> None:
    resolved = ConfigStore().load_configuration("anat", "main")
    current = resolved.values
    historical = {
        key: value
        for key, value in current.items()
        if key not in {"fastsurfer_container", "msmall", "surface_reconstruction_engine"}
    }
    historical_full_fingerprint = configuration_fingerprint("anat", "main", historical)
    old_fingerprint = "historical-anat-scientific-fingerprint"
    new_fingerprint = resolved.module_fingerprint("anat")
    processing = {
        "source_markup": {"id": "main", "lesion": False},
        "bias_correction": {
            "method": "N4BiasFieldCorrection",
            "mask_source": "SynthStrip",
            "mask_application": "hard_mask",
            "bias_field_retained": True,
        },
        "surface_reconstruction": {
            "backend": "FreeSurfer",
            "version": "7.4.1",
            "build": "freesurfer-linux-centos8_x86_64-7.4.1-20230613-7eb8460",
            "skull_stripping": "SynthStrip_external_mask",
            "recon_all_stages": ["autorecon1", "autorecon2", "autorecon3"],
            "external_mask_resampling": "nearest_neighbor",
            "brainmask_intensity_source": "FreeSurfer_normalized_T1",
        },
    }
    old_contract = {
        "contract_schema": 4,
        "module": "anat",
        "configuration": old_fingerprint,
        "processing": processing,
    }
    new_contract = {
        "contract_schema": 7,
        "module": "anat",
        "configuration": new_fingerprint,
        "processing": processing,
    }

    assert canonical_contract(
        old_contract,
        {
            "id": "main",
            "fingerprint": historical_full_fingerprint,
            "resolved": historical,
        },
    ) == canonical_contract(
        new_contract,
        {
            "id": "main",
            "fingerprint": configuration_fingerprint("anat", "main", current),
            "resolved": current,
        },
    )


def test_canonical_contract_distinguishes_revised_anatomical_methods() -> None:
    current = ConfigStore().load_configuration("anat", "main").values
    historical = {
        key: value
        for key, value in current.items()
        if key not in {"lesion", "msmall", "surface_reconstruction_engine"}
    }
    source_markup = {
        "id": "main",
        "project": "demo",
        "subject_dir": "/bids/demo/sub-1",
        "T1w": [],
        "T2w": [],
        "exclude": [],
    }
    old_fingerprint = configuration_fingerprint("anat", "main", historical)
    new_fingerprint = configuration_fingerprint("anat", "main", current)
    old_contract = {
        "module": "anat",
        "configuration": old_fingerprint,
        "processing": {"source_markup": source_markup},
    }
    new_contract = {
        "contract_schema": 3,
        "module": "anat",
        "configuration": new_fingerprint,
        "processing": {
            "source_markup": {**source_markup, "lesion": False},
            "bias_correction": {
                "method": "N4BiasFieldCorrection",
                "mask_source": "SynthStrip",
                "mask_application": "hard_mask",
                "bias_field_retained": True,
            },
            "surface_reconstruction": {
                "backend": "FreeSurfer",
                "version": "7.4.1",
                "build": "freesurfer-linux-ubuntu22_x86_64-7.4.1-20230614-7eb8460",
                "skull_stripping": "SynthStrip_external_mask",
                "recon_all_stages": ["autorecon1", "autorecon2", "autorecon3"],
            },
        },
    }

    assert canonical_contract(
        old_contract,
        {"id": "main", "fingerprint": old_fingerprint, "resolved": historical},
    ) != canonical_contract(
        new_contract,
        {"id": "main", "fingerprint": new_fingerprint, "resolved": current},
    )


def test_lesion_true_remains_scientifically_distinct() -> None:
    ordinary, _ = migrate_contract(_anat_contract())
    lesioned, _ = migrate_contract(_anat_contract(version=4, lesion=True))

    assert ordinary != lesioned
    assert lesioned["processing"]["source_markup"]["lesion"] is True


@pytest.mark.parametrize(
    "module",
    ("func", "clean", "dynconn", "microparcellation", "networks", "contrasts"),
)
def test_source_markup_syntax_does_not_define_artifact_identity(module: str) -> None:
    historical = {
        "module": module,
        "processing": {
            "source_markup": {
                "id": "main",
                "exclude": ["/bids/demo/sub-1/func/aborted_bold.nii.gz"],
            }
        },
    }
    current = {
        "contract_schema": 2,
        "module": module,
        "processing": {
            "source_markup": {
                "id": "main",
                "exclude": ["/bids/demo/sub-1/func/another_bold.nii.gz"],
            }
        },
    }

    migrated_historical, _ = migrate_contract(historical)
    migrated_current, _ = migrate_contract(current)

    assert migrated_historical == migrated_current
    assert "source_markup" not in migrated_current["processing"]


def test_legacy_lesion_backend_fields_retire_after_pipeline_refactor() -> None:
    historical = _anat_contract(version=3, lesion=True)
    historical["processing"]["lesion_reconstruction"] = {"surface_backend": "FastSurfer-LIT"}
    current = _anat_contract(version=4, lesion=True)
    current["processing"]["lesion_reconstruction"] = {"surface_backend": "FastSurfer-LIT"}

    migrated_historical, _ = migrate_contract(historical)
    migrated_current, _ = migrate_contract(current)

    for migrated in (migrated_historical, migrated_current):
        lesion = migrated["processing"]["lesion_reconstruction"]
        assert lesion["pipeline"] == INDETERMINATE
        assert "surface_backend" not in lesion
        assert "fastsurfer_voxel_size_mm" not in lesion


def test_lesion_resolution_migration_leaves_ordinary_anatomy_unchanged() -> None:
    historical = _anat_contract(version=3, lesion=False)
    historical["processing"]["surface_reconstruction"] = {"backend": "FreeSurfer"}
    current = _anat_contract(version=4, lesion=False)
    current["processing"]["surface_reconstruction"] = {"backend": "FreeSurfer"}

    migrated_historical, _ = migrate_contract(historical)
    migrated_current, _ = migrate_contract(current)

    assert migrated_historical == migrated_current


def test_decoupled_lesion_reconstruction_invalidates_only_lesion_anatomy() -> None:
    ordinary_v5 = _anat_contract(version=5, lesion=False)
    ordinary_v5["processing"]["surface_reconstruction"] = {"backend": "FreeSurfer"}
    ordinary_v6 = _anat_contract(version=6, lesion=False)
    ordinary_v6["processing"]["surface_reconstruction"] = {"backend": "FreeSurfer"}
    lesion_v5 = _anat_contract(version=5, lesion=True)
    lesion_v5["processing"]["lesion_reconstruction"] = {"surface_backend": "FastSurfer-LIT"}
    lesion_v6 = _anat_contract(version=6, lesion=True)
    lesion_v6["processing"]["lesion_reconstruction"] = {
        "pipeline": "inpainting_surface_reconstruction_excision"
    }

    migrated_ordinary_v5, _ = migrate_contract(ordinary_v5)
    migrated_ordinary_v6, _ = migrate_contract(ordinary_v6)
    migrated_lesion_v5, _ = migrate_contract(lesion_v5)
    migrated_lesion_v6, _ = migrate_contract(lesion_v6)

    assert migrated_ordinary_v5 == migrated_ordinary_v6
    assert migrated_lesion_v5 != migrated_lesion_v6
    assert migrated_lesion_v5["processing"]["lesion_reconstruction"]["pipeline"] == (INDETERMINATE)


def test_whole_brain_reconstruction_mask_invalidates_only_lesion_anatomy() -> None:
    ordinary_v6 = _anat_contract(version=6, lesion=False)
    ordinary_v7 = _anat_contract(version=7, lesion=False)
    lesion_v6 = _anat_contract(version=6, lesion=True)
    lesion_v6["processing"]["lesion_reconstruction"] = {
        "pipeline": "inpainting_surface_reconstruction_excision"
    }
    lesion_v7 = _anat_contract(version=7, lesion=True)
    lesion_v7["processing"]["lesion_reconstruction"] = {
        "pipeline": "inpainting_surface_reconstruction_excision",
        "reconstruction_brain_mask": "whole_brain_reference",
    }

    migrated_ordinary_v6, _ = migrate_contract(ordinary_v6)
    migrated_ordinary_v7, _ = migrate_contract(ordinary_v7)
    migrated_lesion_v6, _ = migrate_contract(lesion_v6)
    migrated_lesion_v7, _ = migrate_contract(lesion_v7)

    assert migrated_ordinary_v6 == migrated_ordinary_v7
    assert migrated_lesion_v6 != migrated_lesion_v7
    assert (
        migrated_lesion_v6["processing"]["lesion_reconstruction"]["reconstruction_brain_mask"]
        == "neurolit_lesion_mask"
    )


def test_add_field_distinguishes_current_default_from_historical_value() -> None:
    chain = ContractMigrationChain(
        module="example",
        migrations=(
            ContractMigration(
                destination=2,
                summary="Change method default",
                configuration=(AddField("method", default="new", historical="legacy"),),
            ),
        ),
    )

    old_contract, old_configuration = chain.normalize(
        {"module": "example"},
        {},
    )
    new_contract, new_configuration = chain.normalize(
        {"module": "example", "contract_schema": 2},
        {},
    )

    assert old_contract["contract_schema"] == new_contract["contract_schema"] == 2
    assert old_configuration == {"method": "legacy"}
    assert new_configuration == {"method": "new"}


def test_indeterminate_historical_value_cannot_equal_current_default() -> None:
    chain = ContractMigrationChain(
        module="example",
        migrations=(
            ContractMigration(
                destination=2,
                summary="Add an unrecoverable method",
                contract=(AddField("method", default="new", historical=INDETERMINATE),),
            ),
        ),
    )

    old, _ = chain.normalize({"module": "example"})
    current, _ = chain.normalize({"module": "example", "contract_schema": 2})

    assert old["method"] == INDETERMINATE
    assert current["method"] == "new"
    assert old != current


def test_add_field_when_limits_migration_to_selected_contracts() -> None:
    chain = ContractMigrationChain(
        module="example",
        migrations=(
            ContractMigration(
                destination=2,
                summary="Add backend-specific policy",
                contract=(
                    AddFieldWhen(
                        "processing.policy",
                        discriminator="processing.backend",
                        value="selected",
                        default="current",
                        historical="current",
                    ),
                ),
            ),
        ),
    )

    selected, _ = chain.normalize({"module": "example", "processing": {"backend": "selected"}})
    other, _ = chain.normalize({"module": "example", "processing": {"backend": "other"}})

    assert selected["processing"]["policy"] == "current"
    assert "policy" not in other["processing"]


def test_restricted_contract_operations_transform_historical_syntax() -> None:
    chain = ContractMigrationChain(
        module="example",
        migrations=(
            ContractMigration(
                destination=2,
                summary="Normalize method vocabulary",
                contract=(
                    RenameField("old_name", "method"),
                    MapValues("method", {"a": "alpha", "b": "beta"}),
                    RemoveField("temporary", reconstructible=True),
                ),
            ),
        ),
    )

    migrated, _ = chain.normalize({"module": "example", "old_name": "a", "temporary": 1})

    assert migrated == {"module": "example", "method": "alpha", "contract_schema": 2}


def test_contract_chain_rejects_gaps_and_future_versions() -> None:
    with pytest.raises(ValueError, match="contiguous"):
        ContractMigrationChain(
            module="example",
            migrations=(ContractMigration(destination=3, summary="gap"),),
        )

    chain = ContractMigrationChain(module="example")
    with pytest.raises(ValueError, match="Unsupported"):
        chain.normalize({"module": "example", "contract_schema": 2})


def test_fcgradients_before_surface_mesh_used_target_resolution() -> None:
    current = ConfigStore().load_configuration("fcgradients", "main").values
    historical = {key: value for key, value in current.items() if key != "surface_mesh"}
    contract = {"module": "fcgradients", "configuration": "fingerprint", "processing": {}}

    _, migrated = migrate_contract({**contract, "contract_schema": 4}, historical)
    _, fresh = migrate_contract(
        {**contract, "contract_schema": current_contract_schema("fcgradients")}, current
    )

    assert migrated is not None and fresh is not None
    assert migrated["surface_mesh"] == "target"
    assert fresh["surface_mesh"] == current["surface_mesh"] == "fsLR32k"
    assert configuration_fingerprint(
        "fcgradients", "main", migrated, scientific=True
    ) != configuration_fingerprint("fcgradients", "main", fresh, scientific=True)


def _output_contract(module: str) -> dict:
    """Return the full output metadata that a module's worker declares."""
    from nro.orchestration import catalog

    name = {"anat": "anatomical", "func": "functional"}.get(module, module)
    return deepcopy(getattr(catalog, f"{name}_output_contract")())


def _with_output_metadata(module: str, version: int, metadata: dict) -> dict:
    return {
        "contract_schema": version,
        "module": module,
        "configuration": "fingerprint",
        "processing": {"output_metadata": metadata},
    }


@pytest.mark.parametrize("module", MODULE_NAMES)
def test_manifest_field_schemas_do_not_change_canonical_contracts(module: str) -> None:
    from nro.orchestration.contracts import fingerprint

    current = _output_contract(module)
    edited = deepcopy(current)
    schemas = [key for key in edited if key.endswith("_fields")]
    assert schemas, f"{module} output metadata declares no manifest field schema"
    for key in schemas:
        edited[key] = {"field_added_by_a_later_release": "string"}
    # A recorded contract from before this migration, and a new one.
    older = _with_output_metadata(module, current_contract_schema(module) - 1, edited)
    newer = _with_output_metadata(module, current_contract_schema(module), current)

    assert fingerprint(canonical_contract(older)) == fingerprint(canonical_contract(newer))

    markers = [key for key in current if not key.endswith("_fields")]
    if markers:
        changed = deepcopy(current)
        changed[markers[0]] = "a-deliberately-bumped-marker"
        bumped = _with_output_metadata(module, current_contract_schema(module), changed)
        assert fingerprint(canonical_contract(bumped)) != fingerprint(canonical_contract(newer))


# Digests of each module's manifest field schemas. Freshness ignores these
# schemas, so a change to one never reruns science. Before updating a digest,
# decide whether outputs written under the old schema can still be read. If
# they cannot, bump the module's output layout name or marker instead, which
# invalidates them on purpose.
MANIFEST_FIELD_SCHEMA_DIGESTS = {
    "anat": "8b2d4c7564ec45c7",
    "func": "27debc825c1ed6d9",
    "clean": "78f2198eb135ef7c",
    "dynconn": "3fd2b4bd275fe2c1",
    "microparcellation": "13893a2daf8217ef",
    "networks": "4fdb23ccbfd3f2b2",
    "fcgradients": "5b6c5c57fbc9e6e6",
    "contrasts": "aea4517a0762f8b6",
    "froi": "2234b834671186df",
    "isc": "9e332125692a77db",
    "tsnr": "bb73d7fe91dae214",
}


@pytest.mark.parametrize("module", MODULE_NAMES)
def test_manifest_field_schema_changes_are_deliberate(module: str) -> None:
    import hashlib
    import json

    metadata = _output_contract(module)
    schemas = {key: value for key, value in metadata.items() if key.endswith("_fields")}
    digest = hashlib.sha256(json.dumps(schemas, sort_keys=True).encode()).hexdigest()[:16]

    assert digest == MANIFEST_FIELD_SCHEMA_DIGESTS[module], (
        f"The {module} manifest field schemas changed. See the comment above "
        "MANIFEST_FIELD_SCHEMA_DIGESTS before updating the digest."
    )
