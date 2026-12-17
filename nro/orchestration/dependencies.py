"""Resolve workflow-dependent scientific module dependencies."""

from __future__ import annotations

from collections.abc import Mapping

_PRIMARY_DEPENDENCIES: dict[str, str | None] = {
    "anat": None,
    "func": "anat",
    "clean": "func",
    "dynconn": "clean",
    "microparcellation": "clean",
    "networks": None,
    "fcgradients": "dynconn",
    "contrasts": "func",
    "froi": "contrasts",
    "isc": "clean",
    "tsnr": "func",
}

_DIRECT_DEPENDENCIES: dict[str, tuple[str, ...]] = {
    "anat": (),
    "func": ("anat",),
    "clean": ("func", "anat"),
    "dynconn": ("clean",),
    "microparcellation": ("clean", "anat"),
    "networks": (),
    "fcgradients": ("dynconn", "anat"),
    "contrasts": ("func", "anat"),
    "froi": ("contrasts", "networks", "anat"),
    "isc": ("clean",),
    "tsnr": ("func", "anat"),
}


def _network_source(configuration: Mapping[str, object]) -> str:
    source = str(configuration.get("connectivity_source", "dynconn"))
    if source not in {"microparcellation", "dynconn"}:
        raise ValueError(f"Unsupported networks connectivity source: {source}")
    return source


def primary_dependency(module: str, configuration: Mapping[str, object]) -> str | None:
    """Return the module lineage that defines this module's primary ancestry."""

    if module == "networks":
        return _network_source(configuration)
    try:
        return _PRIMARY_DEPENDENCIES[module]
    except KeyError as error:
        raise ValueError(f"Unknown scientific module: {module}") from error


def direct_dependencies(module: str, configuration: Mapping[str, object]) -> tuple[str, ...]:
    """Return direct work-item dependencies for one resolved module configuration."""

    if module == "networks":
        return _network_source(configuration), "anat"
    try:
        return _DIRECT_DEPENDENCIES[module]
    except KeyError as error:
        raise ValueError(f"Unknown scientific module: {module}") from error


_LINEAGE_PARENTS: dict[str, tuple[str, ...]] = {"froi": ("contrasts", "networks")}
"""Modules whose direct dependencies are not all upstream of their primary one.

Each entry lists every lineage that defines the module's identity, primary
first. Other modules have their primary dependency as their only parent.
"""


def lineage_parents(module: str, configuration: Mapping[str, object]) -> tuple[str, ...]:
    """Return the configuration classes whose lineages define this module's identity."""

    if module in _LINEAGE_PARENTS:
        return _LINEAGE_PARENTS[module]
    primary = primary_dependency(module, configuration)
    return (primary,) if primary else ()


def lineage_identity(module: str, config_id: str, parents: Mapping[str, str]) -> dict[str, object]:
    """Return the document hashed into a module lineage fingerprint.

    ``parents`` maps each parent class to its lineage fingerprint. A root has
    ``upstream`` None and a single parent stores its fingerprint directly, as
    lineages always have. Several parents are stored by class.
    """

    if not parents:
        upstream: object = None
    elif len(parents) == 1:
        upstream = next(iter(parents.values()))
    else:
        upstream = dict(sorted(parents.items()))
    return {"module": module, "config_id": config_id, "upstream": upstream}
