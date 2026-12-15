"""Parse, validate, and select intersubject-correlation definitions.

A definition lives at ``isc/NAME.yml`` in a definitions store. It names the
tasks that present matched stimuli and the events columns and timing
resolution that decide whether two runs presented the same sequence. The
``isc`` configuration holds the method settings shared by every definition.
Validation reads no data.
"""

from __future__ import annotations

import re
from copy import deepcopy
from pathlib import Path

from nro.definitions.parsing import parse_mapping
from nro.site.configuration import definitions_roots

NAME = re.compile(r"[A-Za-z0-9]+")
"""Definition names are BIDS label values, because outputs carry ``isc-NAME``."""

_SET_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_FIELDS = {"description", "isc_set", "tasks", "stimulus_columns", "timing_resolution_seconds"}
DEFAULT_STIMULUS_COLUMNS = ("trial_type", "stim_file")
DEFAULT_TIMING_RESOLUTION_SECONDS = 0.01


def isc_memberships(definition: dict) -> tuple[str, ...]:
    """Return the sets a definition belongs to, without validating other fields."""
    sets = definition.get("isc_set", [])
    sets = [sets] if isinstance(sets, str) else sets
    if not isinstance(sets, list) or any(
        not isinstance(value, str) or not _SET_NAME.fullmatch(value) for value in sets
    ):
        raise ValueError("isc_set must be a name or list of names")
    return tuple(dict.fromkeys(sets))


def _strings(value: object, field: str) -> list[str]:
    value = [value] if isinstance(value, str) else value
    if (
        not isinstance(value, list)
        or not value
        or any(not isinstance(item, str) or not item.strip() for item in value)
    ):
        raise ValueError(f"{field} must be a nonempty name or list of names")
    return list(dict.fromkeys(item.strip() for item in value))


def validate_definition(value: object) -> dict:
    """Return a definition with defaults filled, or raise ValueError."""
    if not isinstance(value, dict):
        raise ValueError("An isc definition must be a YAML mapping")
    unknown = set(value) - _FIELDS
    if unknown:
        raise ValueError(f"Unsupported isc definition fields: {', '.join(sorted(unknown))}")
    if "tasks" not in value:
        raise ValueError("An isc definition must list its matched tasks in tasks")
    resolution = value.get("timing_resolution_seconds", DEFAULT_TIMING_RESOLUTION_SECONDS)
    if isinstance(resolution, bool) or not isinstance(resolution, (int, float)) or resolution <= 0:
        raise ValueError("timing_resolution_seconds must be a positive number")
    result = {
        "isc_set": list(isc_memberships(value)),
        "tasks": _strings(value["tasks"], "tasks"),
        "stimulus_columns": _strings(
            value.get("stimulus_columns", list(DEFAULT_STIMULUS_COLUMNS)), "stimulus_columns"
        ),
        "timing_resolution_seconds": float(resolution),
    }
    if "description" in value:
        if not isinstance(value["description"], str):
            raise ValueError("description must be text")
        result["description"] = value["description"]
    return result


def scientific_definition(definition: dict) -> dict:
    """Return the fields that change results, excluding set membership and description."""
    validated = validate_definition(definition)
    return {
        key: deepcopy(value)
        for key, value in validated.items()
        if key not in {"isc_set", "description"}
    }


def _directories(root: Path | None) -> tuple[Path, ...]:
    if root is not None:
        return (Path(root),)
    return tuple(store / "isc" for store in definitions_roots())


def definition_path(name: str, root: Path | None = None) -> Path:
    """Resolve a definition name to its YAML file in the definitions chain."""
    if not NAME.fullmatch(name):
        raise ValueError("An isc definition name uses only letters and digits")
    directories = _directories(root)
    for directory in directories:
        path = directory / f"{name}.yml"
        if path.is_file():
            return path
    return directories[0] / f"{name}.yml"


def load_definition(name: str, root: Path | None = None) -> dict:
    """Load and validate one registered isc definition."""
    path = definition_path(name, root)
    return validate_definition(parse_mapping(path.read_text(), source=str(path)))


def select_definitions(*, isc=(), isc_sets=None, root: Path | None = None) -> dict[str, dict]:
    """Select validated definitions by name and set.

    ``isc_sets=None`` selects set ``main`` unless names are given. Names and
    sets intersect when both are given. Earlier stores in the definitions chain
    shadow later ones.
    """
    sets = ("main",) if isc_sets is None and not isc else tuple(isc_sets or ())
    selected: dict[str, dict] = {}
    seen: set[str] = set()
    for directory in _directories(root):
        for path in sorted(directory.glob("*.yml")):
            name = path.stem
            if name in seen or not NAME.fullmatch(name):
                continue
            seen.add(name)
            if isc and name not in isc:
                continue
            definition = validate_definition(parse_mapping(path.read_text(), source=str(path)))
            if sets and not set(sets).intersection(definition["isc_set"]):
                continue
            selected[name] = definition
    missing = sorted(set(isc) - seen)
    if missing:
        raise ValueError(f"Unknown isc definition(s): {', '.join(missing)}")
    return selected
