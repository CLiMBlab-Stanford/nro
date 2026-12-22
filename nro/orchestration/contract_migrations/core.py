"""Normalize scientific artifact contracts through restricted migrations."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

INDETERMINATE = {"nro_historical_value": "indeterminate"}


def _path(value: str | Sequence[str]) -> tuple[str, ...]:
    result = tuple(value.split(".")) if isinstance(value, str) else tuple(value)
    if not result or any(not item for item in result):
        raise ValueError("Contract migration paths must contain nonempty keys")
    return result


def _parent(document: dict[str, Any], path: tuple[str, ...]) -> dict[str, Any] | None:
    current = document
    for key in path[:-1]:
        value = current.get(key)
        if not isinstance(value, dict):
            return None
        current = value
    return current


def _value(document: dict[str, Any], path: tuple[str, ...]) -> Any:
    current: Any = document
    for key in path:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return current


@dataclass(frozen=True)
class AddField:
    """Add one field with distinct current and historical meanings."""

    path: tuple[str, ...]
    default: Any
    historical: Any

    def __init__(self, path: str | Sequence[str], *, default: Any, historical: Any) -> None:
        """Declare the current default and the meaning of historical absence."""
        object.__setattr__(self, "path", _path(path))
        object.__setattr__(self, "default", deepcopy(default))
        object.__setattr__(self, "historical", deepcopy(historical))

    def apply_historical(self, document: dict[str, Any]) -> None:
        """Impute the declared historical meaning when its parent exists."""
        parent = _parent(document, self.path)
        if parent is not None and self.path[-1] not in parent:
            parent[self.path[-1]] = deepcopy(self.historical)

    def apply_default(self, document: dict[str, Any]) -> None:
        """Impute the current default when its parent exists."""
        parent = _parent(document, self.path)
        if parent is not None and self.path[-1] not in parent:
            parent[self.path[-1]] = deepcopy(self.default)


@dataclass(frozen=True)
class AddFieldWhen:
    """Add one field only when a discriminator has the selected value."""

    path: tuple[str, ...]
    discriminator: tuple[str, ...]
    value: Any
    default: Any
    historical: Any

    def __init__(
        self,
        path: str | Sequence[str],
        *,
        discriminator: str | Sequence[str],
        value: Any,
        default: Any,
        historical: Any,
    ) -> None:
        """Declare a conditional field addition and both meanings of absence."""
        object.__setattr__(self, "path", _path(path))
        object.__setattr__(self, "discriminator", _path(discriminator))
        object.__setattr__(self, "value", deepcopy(value))
        object.__setattr__(self, "default", deepcopy(default))
        object.__setattr__(self, "historical", deepcopy(historical))

    def apply_historical(self, document: dict[str, Any]) -> None:
        """Impute historical meaning when the discriminator matches."""
        if _value(document, self.discriminator) != self.value:
            return
        parent = _parent(document, self.path)
        if parent is not None and self.path[-1] not in parent:
            parent[self.path[-1]] = deepcopy(self.historical)

    def apply_default(self, document: dict[str, Any]) -> None:
        """Impute the current default when the discriminator matches."""
        if _value(document, self.discriminator) != self.value:
            return
        parent = _parent(document, self.path)
        if parent is not None and self.path[-1] not in parent:
            parent[self.path[-1]] = deepcopy(self.default)


@dataclass(frozen=True)
class RenameField:
    """Move a historical field without changing its value."""

    source: tuple[str, ...]
    destination: tuple[str, ...]

    def __init__(self, source: str | Sequence[str], destination: str | Sequence[str]) -> None:
        """Declare the old and current locations of one field."""
        object.__setattr__(self, "source", _path(source))
        object.__setattr__(self, "destination", _path(destination))

    def apply_historical(self, document: dict[str, Any]) -> None:
        """Move the source value or leave an absent optional field absent."""
        source_parent = _parent(document, self.source)
        if source_parent is None or self.source[-1] not in source_parent:
            return
        destination_parent = _parent(document, self.destination)
        if destination_parent is None:
            raise ValueError("Contract migration destination parent is absent")
        if self.destination[-1] in destination_parent:
            raise ValueError("Contract migration destination already exists")
        destination_parent[self.destination[-1]] = source_parent.pop(self.source[-1])

    def apply_default(self, document: dict[str, Any]) -> None:
        """Leave current syntax unchanged."""


@dataclass(frozen=True)
class RemoveField:
    """Remove a field declared irrelevant to current scientific identity."""

    path: tuple[str, ...]
    reconstructible: bool

    def __init__(self, path: str | Sequence[str], *, reconstructible: bool) -> None:
        """Declare a removable field whose value no longer carries meaning."""
        if not reconstructible:
            raise ValueError("Removed contract fields must be declared reconstructible")
        object.__setattr__(self, "path", _path(path))
        object.__setattr__(self, "reconstructible", True)

    def apply_historical(self, document: dict[str, Any]) -> None:
        """Remove the retired field when present."""
        parent = _parent(document, self.path)
        if parent is not None:
            parent.pop(self.path[-1], None)

    def apply_default(self, document: dict[str, Any]) -> None:
        """Remove retired syntax from current input as well."""
        self.apply_historical(document)


@dataclass(frozen=True)
class RemoveMatchingFields:
    """Remove every key of one mapping whose name matches a pattern.

    Use this when a family of fields, rather than one known path, is declared
    irrelevant to scientific identity. ``pattern`` is a regular expression
    matched against each whole key of the mapping at ``parent``.
    """

    parent: tuple[str, ...]
    pattern: str

    def __init__(self, parent: str | Sequence[str], *, pattern: str) -> None:
        """Declare the mapping and the key pattern whose fields are removed."""
        re.compile(pattern)
        object.__setattr__(self, "parent", _path(parent))
        object.__setattr__(self, "pattern", pattern)

    def apply_historical(self, document: dict[str, Any]) -> None:
        """Remove matching keys when the mapping is present."""
        mapping = _value(document, self.parent)
        if isinstance(mapping, dict):
            for key in [key for key in mapping if re.fullmatch(self.pattern, key)]:
                del mapping[key]

    def apply_default(self, document: dict[str, Any]) -> None:
        """Remove matching keys from current input as well."""
        self.apply_historical(document)


@dataclass(frozen=True)
class MapValues:
    """Map every admitted historical scalar value to current syntax."""

    path: tuple[str, ...]
    mapping: Mapping[Any, Any]

    def __init__(self, path: str | Sequence[str], mapping: Mapping[Any, Any]) -> None:
        """Declare an exhaustive mapping from historical to current values."""
        if not mapping:
            raise ValueError("Contract value mappings cannot be empty")
        object.__setattr__(self, "path", _path(path))
        object.__setattr__(self, "mapping", deepcopy(dict(mapping)))

    def apply_historical(self, document: dict[str, Any]) -> None:
        """Replace a present value or reject an incomplete mapping."""
        parent = _parent(document, self.path)
        if parent is None or self.path[-1] not in parent:
            return
        value = parent[self.path[-1]]
        try:
            parent[self.path[-1]] = deepcopy(self.mapping[value])
        except (KeyError, TypeError) as error:
            raise ValueError(
                f"Contract migration has no mapping for {'.'.join(self.path)}={value!r}"
            ) from error

    def apply_default(self, document: dict[str, Any]) -> None:
        """Leave current values unchanged."""


@dataclass(frozen=True)
class MapListItems:
    """Map every item of an admitted historical list to current syntax."""

    path: tuple[str, ...]
    mapping: Mapping[Any, Any]

    def __init__(self, path: str | Sequence[str], mapping: Mapping[Any, Any]) -> None:
        """Declare an exhaustive mapping from historical to current list items."""
        if not mapping:
            raise ValueError("Contract value mappings cannot be empty")
        object.__setattr__(self, "path", _path(path))
        object.__setattr__(self, "mapping", deepcopy(dict(mapping)))

    def apply_historical(self, document: dict[str, Any]) -> None:
        """Replace the items of a present list or reject an incomplete mapping."""
        parent = _parent(document, self.path)
        if parent is None or self.path[-1] not in parent:
            return
        value = parent[self.path[-1]]
        if not isinstance(value, list):
            raise ValueError(f"Contract migration expected a list at {'.'.join(self.path)}")
        try:
            parent[self.path[-1]] = [deepcopy(self.mapping[item]) for item in value]
        except (KeyError, TypeError) as error:
            raise ValueError(
                f"Contract migration has no mapping for an item of {'.'.join(self.path)}={value!r}"
            ) from error

    def apply_default(self, document: dict[str, Any]) -> None:
        """Leave current values unchanged."""


@dataclass(frozen=True)
class RemoveInputs:
    """Remove recorded inputs that a contract no longer identifies by path.

    Use this only for files that now enter the contract by another identity,
    such as resources packaged with the nro source and identified by a
    version number. ``pattern`` is a regular expression searched in each
    recorded input path.
    """

    pattern: str
    replacement: str

    def __init__(self, pattern: str, *, replacement: str) -> None:
        """Declare the removed paths and the field that now identifies them."""
        re.compile(pattern)
        if not replacement.strip():
            raise ValueError("Removed contract inputs must name their replacement identity")
        object.__setattr__(self, "pattern", pattern)
        object.__setattr__(self, "replacement", replacement)

    def apply_historical(self, document: dict[str, Any]) -> None:
        """Drop matching paths from a recorded ``inputs`` list.

        Work-item contracts record each input as a path. Scientific contracts
        record a direct input as ``{"source": path}``; both forms are removed.
        """
        inputs = document.get("inputs")
        if isinstance(inputs, list):
            document["inputs"] = [item for item in inputs if not self._removed(item)]

    def _removed(self, item: Any) -> bool:
        if isinstance(item, dict) and set(item) == {"source"}:
            item = item["source"]
        return isinstance(item, str) and re.search(self.pattern, item) is not None

    def apply_default(self, document: dict[str, Any]) -> None:
        """Drop matching paths from current input as well."""
        self.apply_historical(document)

    def matches(self, path: str) -> bool:
        """Return whether one recorded input path is removed."""
        return re.search(self.pattern, path) is not None


@dataclass(frozen=True)
class FillFromInputs:
    """Fill an empty path list with the recorded inputs that it now names.

    Use this when a contract field begins to restate a selection that the
    contract already records as inputs. ``pattern`` is a regular expression
    searched in each recorded input path; matching paths keep their recorded
    order. A nonempty field is left unchanged.
    """

    path: tuple[str, ...]
    pattern: str

    def __init__(self, path: str | Sequence[str], *, pattern: str) -> None:
        """Declare the filled field and the inputs that it restates."""
        re.compile(pattern)
        object.__setattr__(self, "path", _path(path))
        object.__setattr__(self, "pattern", pattern)

    def apply_historical(self, document: dict[str, Any]) -> None:
        """Replace an empty list with the matching recorded input paths."""
        parent = _parent(document, self.path)
        if parent is None or parent.get(self.path[-1]) != []:
            return
        inputs = document.get("inputs")
        if not isinstance(inputs, list):
            return
        sources = [
            item["source"] if isinstance(item, dict) and set(item) == {"source"} else item
            for item in inputs
        ]
        parent[self.path[-1]] = [
            item for item in sources if isinstance(item, str) and re.search(self.pattern, item)
        ]

    def apply_default(self, document: dict[str, Any]) -> None:
        """Current contracts already record the selection."""


Operation = (
    AddField
    | AddFieldWhen
    | RenameField
    | RemoveField
    | RemoveMatchingFields
    | MapValues
    | MapListItems
    | RemoveInputs
    | FillFromInputs
)


@dataclass(frozen=True)
class ContractMigration:
    """Describe one module contract transition from its preceding version."""

    destination: int
    summary: str
    contract: tuple[Operation, ...] = ()
    configuration: tuple[Operation, ...] = ()

    def __post_init__(self) -> None:
        if self.destination < 2:
            raise ValueError("Contract migration destinations must follow baseline version 1")
        if not self.summary.strip():
            raise ValueError("Contract migrations require a summary")


@dataclass(frozen=True)
class ContractMigrationChain:
    """Apply one module's contiguous scientific-contract history."""

    module: str
    migrations: tuple[ContractMigration, ...] = ()
    baseline_version: int = 1

    def __post_init__(self) -> None:
        expected = tuple(range(self.baseline_version + 1, self.current_version + 1))
        actual = tuple(item.destination for item in self.migrations)
        if actual != expected:
            raise ValueError(
                f"{self.module} contract migrations must be contiguous after "
                f"{self.baseline_version}: {actual}"
            )

    @property
    def current_version(self) -> int:
        """Return the schema derived from the immutable baseline and chain."""
        return self.baseline_version + len(self.migrations)

    def normalize(
        self,
        contract: Mapping[str, Any],
        configuration: Mapping[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Return current canonical views without mutating recorded evidence."""
        result = deepcopy(dict(contract))
        resolved = deepcopy(dict(configuration)) if configuration is not None else None
        raw_version = result.get("contract_schema", self.baseline_version)
        if isinstance(raw_version, bool) or not isinstance(raw_version, int):
            raise ValueError("Artifact contract schema must be an integer")
        if not self.baseline_version <= raw_version <= self.current_version:
            raise ValueError(
                f"Unsupported {self.module} artifact contract schema {raw_version}; "
                f"supported range is {self.baseline_version}..{self.current_version}"
            )
        for migration in self.migrations:
            if migration.destination <= raw_version:
                continue
            for operation in migration.contract:
                operation.apply_historical(result)
            if resolved is not None:
                for operation in migration.configuration:
                    operation.apply_historical(resolved)
        for migration in self.migrations:
            for operation in migration.contract:
                operation.apply_default(result)
            if resolved is not None:
                for operation in migration.configuration:
                    operation.apply_default(resolved)
        result["contract_schema"] = self.current_version
        return result, resolved
