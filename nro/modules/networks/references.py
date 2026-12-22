"""Packaged population references used for network labeling."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from nro.definitions.network_references import (
    DEFAULT_REFERENCE_IDENTIFIERS,
    LABELING_REFERENCES_VERSION,
    REFERENCE_IDENTIFIERS,
    SURFACE_ATLAS_FILES,
    SURFACE_ATLAS_METADATA,
    SURFACE_REFERENCE_IDENTIFIERS,
    VOLUME_REFERENCE_FILES,
)

_RESOURCE_DIR = Path(__file__).with_name("resources")
FSAVERAGE6_VERTICES = 40962


@dataclass(frozen=True)
class ReferenceAtlas:
    """A named packaged population map used for network labeling.

    A ``surface`` reference is one named column of the fsaverage6 metric files;
    a ``volume`` reference is one MNI152NLin2009cAsym image.
    """

    identifier: str
    kind: str
    filenames: tuple[str, ...]

    @property
    def paths(self) -> tuple[Path, ...]:
        """Return the installed resource files that hold this reference."""
        return tuple(_RESOURCE_DIR / filename for filename in self.filenames)

    @property
    def path(self) -> Path:
        """Return the installed image of a volume reference."""
        if self.kind != "volume":
            raise ValueError(f"Surface reference {self.identifier} spans several files")
        return self.paths[0]


REFERENCE_ATLASES = (
    *(
        ReferenceAtlas(identifier, "surface", (*SURFACE_ATLAS_FILES, SURFACE_ATLAS_METADATA))
        for identifier in SURFACE_REFERENCE_IDENTIFIERS
    ),
    *(
        ReferenceAtlas(identifier, "volume", (filename,))
        for identifier, filename in VOLUME_REFERENCE_FILES
    ),
)
__all__ = [
    "DEFAULT_REFERENCE_IDENTIFIERS",
    "LABELING_REFERENCES_VERSION",
    "REFERENCE_ATLASES",
    "REFERENCE_IDENTIFIERS",
    "ReferenceAtlas",
    "reference_atlases",
    "reference_digests",
    "reference_paths",
    "surface_reference_maps",
]

_BY_IDENTIFIER = {atlas.identifier: atlas for atlas in REFERENCE_ATLASES}


def reference_atlases(
    identifiers: Iterable[str] = DEFAULT_REFERENCE_IDENTIFIERS,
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


def reference_paths(
    identifiers: Iterable[str] = DEFAULT_REFERENCE_IDENTIFIERS,
) -> tuple[Path, ...]:
    """Return the installed files that hold the selected references, without repeats.

    Raises FileNotFoundError when an installed resource is absent.
    """
    paths = tuple(
        dict.fromkeys(path for atlas in reference_atlases(identifiers) for path in atlas.paths)
    )
    missing = tuple(path for path in paths if not path.is_file())
    if missing:
        raise FileNotFoundError(
            "Missing network-labeling reference atlas resources: "
            + ", ".join(str(path) for path in missing)
        )
    return paths


@lru_cache(maxsize=None)
def _digest(paths: tuple[Path, ...]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def reference_digests(
    identifiers: Iterable[str] = DEFAULT_REFERENCE_IDENTIFIERS,
) -> dict[str, str]:
    """Return the SHA-256 digest of each selected reference's files, keyed by identifier.

    The empirical surface references share one digest of the files that hold them.
    """
    atlases = reference_atlases(identifiers)
    reference_paths(atlas.identifier for atlas in atlases)
    return {atlas.identifier: _digest(atlas.paths) for atlas in atlases}


def surface_reference_maps(identifiers: Iterable[str]) -> dict[str, dict[str, np.ndarray]]:
    """Return the selected fsaverage6 surface references by identifier and hemisphere.

    Each value is a float32 array of fsaverage6 vertices for hemisphere ``L``
    or ``R``. It is NaN on the medial wall and wherever the atlas is undefined.
    """
    import nibabel as nib

    selected = [atlas.identifier for atlas in reference_atlases(identifiers)]
    if any(identifier not in SURFACE_REFERENCE_IDENTIFIERS for identifier in selected):
        raise ValueError("Only surface references come from the fsaverage6 atlas")
    reference_paths(selected)
    maps: dict[str, dict[str, np.ndarray]] = {identifier: {} for identifier in selected}
    for hemisphere, filename in zip(("L", "R"), SURFACE_ATLAS_FILES):
        image = nib.load(str(_RESOURCE_DIR / filename))
        columns = {
            str(array.meta.get("Name")): np.asarray(array.data, dtype=np.float32)
            for array in image.darrays
        }
        for identifier in selected:
            values = columns.get(identifier)
            if values is None or values.shape != (FSAVERAGE6_VERTICES,):
                raise ValueError(f"{filename} lacks an fsaverage6 column named {identifier}")
            maps[identifier][hemisphere] = values
    return maps
