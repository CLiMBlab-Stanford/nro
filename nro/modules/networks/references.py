"""Packaged population references used for network labeling."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from nro.definitions.network_references import (
    LABELING_REFERENCES_VERSION,
    REFERENCE_FILES,
    REFERENCE_IDENTIFIERS,
)

_RESOURCE_DIR = Path(__file__).with_name("resources")


@dataclass(frozen=True)
class ReferenceAtlas:
    """A named bundled population map used for heuristic network labeling."""

    identifier: str
    filename: str

    @property
    def path(self) -> Path:
        """Return the installed resource path for this reference atlas."""
        return _RESOURCE_DIR / self.filename


REFERENCE_ATLASES = tuple(
    ReferenceAtlas(identifier, filename) for identifier, filename in REFERENCE_FILES
)
__all__ = [
    "LABELING_REFERENCES_VERSION",
    "REFERENCE_ATLASES",
    "REFERENCE_IDENTIFIERS",
    "ReferenceAtlas",
    "reference_atlases",
    "reference_digests",
    "reference_paths",
]

_BY_IDENTIFIER = {atlas.identifier: atlas for atlas in REFERENCE_ATLASES}


def reference_atlases(
    identifiers: Iterable[str] = REFERENCE_IDENTIFIERS,
) -> tuple[ReferenceAtlas, ...]:
    """Return the selected packaged atlases in the order given.

    Raises ValueError for an unknown or repeated identifier.
    """
    selected = tuple(identifiers)
    unknown = [identifier for identifier in selected if identifier not in _BY_IDENTIFIER]
    if unknown:
        raise ValueError(
            "Unknown network-labeling reference(s): "
            + ", ".join(unknown)
            + "; choose from "
            + ", ".join(REFERENCE_IDENTIFIERS)
        )
    if len(set(selected)) != len(selected):
        raise ValueError("Network-labeling references must not repeat")
    return tuple(_BY_IDENTIFIER[identifier] for identifier in selected)


def reference_paths(identifiers: Iterable[str] = REFERENCE_IDENTIFIERS) -> tuple[Path, ...]:
    """Return installed paths for the selected packaged atlases.

    Raises FileNotFoundError when an installed resource is absent.
    """
    paths = tuple(atlas.path for atlas in reference_atlases(identifiers))
    missing = tuple(path for path in paths if not path.is_file())
    if missing:
        raise FileNotFoundError(
            "Missing network-labeling reference atlas resources: "
            + ", ".join(str(path) for path in missing)
        )
    return paths


@lru_cache(maxsize=None)
def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference_digests(identifiers: Iterable[str] = REFERENCE_IDENTIFIERS) -> dict[str, str]:
    """Return the SHA-256 digest of each selected atlas, keyed by identifier."""
    atlases = reference_atlases(identifiers)
    reference_paths(atlas.identifier for atlas in atlases)
    return {atlas.identifier: _digest(atlas.path) for atlas in atlases}
