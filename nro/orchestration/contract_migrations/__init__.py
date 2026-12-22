"""Module-specific scientific artifact-contract migration chains."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from nro.definitions.network_references import (
    DEFAULT_REFERENCE_IDENTIFIERS,
    VERSION_1_REFERENCE_IDENTIFIERS,
)
from nro.modules import MODULE_NAMES

from .anat import CHAIN as ANAT_CHAIN
from .core import (
    INDETERMINATE,
    AddField,
    AddFieldWhen,
    ContractMigration,
    ContractMigrationChain,
    FillFromInputs,
    MapListItems,
    MapValues,
    RemoveField,
    RemoveInputs,
    RemoveMatchingFields,
    RenameField,
)


def _source_selection_chain(module: str, *extensions: ContractMigration) -> ContractMigrationChain:
    return ContractMigrationChain(
        module=module,
        migrations=(
            ContractMigration(
                destination=2,
                summary="Derive source selection from declared inputs instead of markup syntax",
                contract=(RemoveField("processing.source_markup", reconstructible=True),),
            ),
            ContractMigration(
                destination=3,
                summary="Track inherited source metadata by declared scientific fields",
            ),
            ContractMigration(
                destination=4,
                summary="Treat the host container runtime as execution infrastructure",
            ),
            *extensions,
        ),
    )


FCGRADIENTS_CHAIN = _source_selection_chain(
    "fcgradients",
    ContractMigration(
        destination=5,
        summary="Compute surface gradients on a 32k fsLR intermediate mesh",
        configuration=(AddField("surface_mesh", default="fsLR32k", historical="target"),),
    ),
)

CLEAN_CHAIN = _source_selection_chain(
    "clean",
    ContractMigration(
        destination=5,
        summary="Select the stimulus annotation that task regression expands presentations with",
        configuration=(AddField("task_annotation", default="none", historical="none"),),
    ),
)

# Packaged network-labeling reference maps, whether run from a checkout or
# from an implementation-cache snapshot.
NETWORKS_PACKAGED_REFERENCES = RemoveInputs(
    r"/nro/modules/networks/resources/[^/]+$",
    replacement="processing.labeling_references",
)

NETWORKS_CHAIN = _source_selection_chain(
    "networks",
    ContractMigration(
        destination=5,
        summary="Identify packaged labeling references by version instead of path",
        contract=(
            NETWORKS_PACKAGED_REFERENCES,
            AddField("processing.labeling_references", default=1, historical=1),
        ),
        configuration=(
            AddField(
                "labeling.references",
                default=list(DEFAULT_REFERENCE_IDENTIFIERS),
                historical=list(VERSION_1_REFERENCE_IDENTIFIERS),
            ),
        ),
    ),
)

# Field-by-field manifest schemas describe the files a module writes. Module
# code defines them, so they are not scientific identity. The layout name and
# the method markers in output_metadata stay in the contract; bumping a layout
# is how a developer invalidates earlier outputs on purpose.
MANIFEST_SCHEMAS = RemoveMatchingFields("processing.output_metadata", pattern=r".+_fields")


def _without_manifest_schemas(chain: ContractMigrationChain) -> ContractMigrationChain:
    return ContractMigrationChain(
        module=chain.module,
        baseline_version=chain.baseline_version,
        migrations=(
            *chain.migrations,
            ContractMigration(
                destination=chain.current_version + 1,
                summary="Compare output metadata without the code-defined manifest field schemas",
                contract=(MANIFEST_SCHEMAS,),
            ),
        ),
    )


_CHAINS = {
    module: ANAT_CHAIN
    if module == "anat"
    else FCGRADIENTS_CHAIN
    if module == "fcgradients"
    else CLEAN_CHAIN
    if module == "clean"
    else NETWORKS_CHAIN
    if module == "networks"
    else _source_selection_chain(module)
    for module in MODULE_NAMES
}
CHAINS = {module: _without_manifest_schemas(chain) for module, chain in _CHAINS.items()}

# Version-2 labeling references give the DU15 identifiers to the empirical
# maps. Recorded selections keep naming the DU15 volumes they used, and the
# new assignment rule makes earlier networks stale, which refits them.
CHAINS["networks"] = ContractMigrationChain(
    module="networks",
    baseline_version=CHAINS["networks"].baseline_version,
    migrations=(
        *CHAINS["networks"].migrations,
        ContractMigration(
            destination=CHAINS["networks"].current_version + 1,
            summary="Label networks one to one against the empirical reference atlas",
            configuration=(
                MapListItems("labeling.references", VERSION_1_REFERENCE_IDENTIFIERS),
                AddField("labeling.assignment", default="one_to_one", historical="independent"),
            ),
        ),
    ),
)


def current_contract_schema(module: str) -> int:
    """Return a built-in schema, or the baseline for a branch extension."""
    return CHAINS.get(module, ContractMigrationChain(module=module)).current_version


def retired_input(module: str, path: str) -> bool:
    """Return whether a migration removed this recorded input from ``module`` contracts.

    Freshness checks use this to ignore the same paths in recorded input
    inventories.
    """
    chain = CHAINS.get(module)
    if chain is None:
        return False
    return any(
        isinstance(operation, RemoveInputs) and operation.matches(path)
        for migration in chain.migrations
        for operation in migration.contract
    )


def migrate_contract(
    contract: Mapping[str, Any],
    configuration: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Normalize a recorded contract and optional configuration snapshot."""
    module = contract.get("module")
    if not isinstance(module, str) or not module:
        raise ValueError(f"Unknown artifact contract module: {module!r}")
    chain = CHAINS.get(module, ContractMigrationChain(module=module))
    return chain.normalize(contract, configuration)


__all__ = [
    "INDETERMINATE",
    "AddField",
    "AddFieldWhen",
    "ContractMigration",
    "ContractMigrationChain",
    "FillFromInputs",
    "MapListItems",
    "MapValues",
    "RemoveField",
    "RemoveInputs",
    "RemoveMatchingFields",
    "RenameField",
    "current_contract_schema",
    "migrate_contract",
    "retired_input",
]
