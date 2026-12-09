"""Shared location layout for contrast maps, network maps, and fROI masks.

`contrasts` publishes every location of its target: all voxels of the
functional grid, or every left then right surface vertex. fROI arrays use that
layout. Network CIFTIs may address fewer locations, so their maps are placed
into the layout by brain-model position, with NaN elsewhere.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np

_STRUCTURES = ("CIFTI_STRUCTURE_CORTEX_LEFT", "CIFTI_STRUCTURE_CORTEX_RIGHT")


@dataclass(frozen=True)
class Layout:
    """Ordered locations of one space.

    Volumes list every voxel of ``shape`` in C order. Surfaces list the left
    then the right hemisphere's vertices, with ``counts`` vertices each.
    """

    domain: str
    shape: tuple[int, ...] = ()
    affine: tuple[tuple[float, ...], ...] = ()
    counts: tuple[int, ...] = ()

    @property
    def size(self) -> int:
        """Return the number of locations."""
        return int(np.prod(self.shape)) if self.domain == "volume" else int(sum(self.counts))

    @classmethod
    def from_geometry(cls, geometry: dict) -> Layout:
        """Build a layout from the ``geometry`` record of a `contrasts` manifest."""
        if geometry["domain"] == "volume":
            return cls(
                "volume",
                shape=tuple(int(v) for v in geometry["shape"]),
                affine=tuple(tuple(float(x) for x in row) for row in geometry["affine"]),
            )
        return cls("surface", counts=tuple(int(v) for v in geometry["counts"]))

    @classmethod
    def from_axis(cls, axis) -> Layout:
        """Build the full layout that a CIFTI brain-model axis belongs to."""
        structures = [name for name, _, _ in axis.iter_structures()]
        if set(structures) <= set(_STRUCTURES) and structures:
            counts = tuple(int(axis.nvertices[name]) for name in _STRUCTURES)
            return cls("surface", counts=counts)
        if axis.volume_shape is None:
            raise ValueError("CIFTI brain models are neither cortical surfaces nor a volume")
        return cls(
            "volume",
            shape=tuple(int(v) for v in axis.volume_shape),
            affine=tuple(tuple(float(x) for x in row) for row in axis.affine),
        )

    def same_space(self, other: Layout) -> bool:
        """Return whether two layouts address the same locations."""
        if self.domain != other.domain:
            return False
        if self.domain == "surface":
            return self.counts == other.counts
        return self.shape == other.shape and np.allclose(self.affine, other.affine, atol=1e-4)

    def brain_axis(self):
        """Return a CIFTI brain-model axis that lists every location."""
        if self.domain == "volume":
            return nib.cifti2.BrainModelAxis.from_mask(
                np.ones(self.shape, dtype=bool),
                affine=np.asarray(self.affine),
                name="CIFTI_STRUCTURE_OTHER",
            )
        axis = None
        for structure, count in zip(_STRUCTURES, self.counts, strict=True):
            part = nib.cifti2.BrainModelAxis.from_surface(np.arange(count), count, name=structure)
            axis = part if axis is None else axis + part
        return axis

    def positions(self, axis) -> np.ndarray:
        """Return each CIFTI brain-model entry's position in this layout.

        Raises:
            ValueError: The axis belongs to a different space.
        """
        if not self.same_space(Layout.from_axis(axis)):
            raise ValueError("A CIFTI map is not in the space of the contrast maps")
        if self.domain == "volume":
            return np.ravel_multi_index(tuple(axis.voxel.T), self.shape)
        offsets = dict(zip(_STRUCTURES, np.cumsum((0, *self.counts[:-1])), strict=True))
        positions = np.empty(len(axis), dtype=np.int64)
        for name, indices, _ in axis.iter_structures():
            positions[indices] = offsets[name] + axis.vertex[indices]
        return positions


def load_aligned(path: Path, values: np.ndarray, layout: Layout) -> np.ndarray:
    """Place one CIFTI map's values into ``layout``, with NaN at unaddressed locations."""
    axis = nib.load(str(path)).header.get_axis(1)
    result = np.full(layout.size, np.nan)
    result[layout.positions(axis)] = values
    return result


def write_maps(path: Path, names: list[str], maps: list[np.ndarray], layout: Layout) -> None:
    """Write named maps over every location of ``layout`` as a dense-scalar CIFTI."""
    from nro.engine.io import atomic_output_path

    image = nib.Cifti2Image(
        np.vstack([np.asarray(m, dtype=np.float32) for m in maps]),
        header=nib.cifti2.Cifti2Header.from_axes(
            (nib.cifti2.ScalarAxis(names), layout.brain_axis())
        ),
        dtype=np.float32,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output_path(path) as staged:
        nib.save(image, staged)
