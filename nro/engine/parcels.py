"""Packaged parcel sets for fROI analyses and their projection into analysis spaces.

The parcels are population maps on a 2 mm MNI grid. Their source sites state
no redistribution terms, so `nro setup` downloads them into the template
directory instead of shipping them with the source. ``parcel_resources.json``
pins each download by MD5 and names its regions.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import zipfile
from functools import lru_cache
from pathlib import Path

PARCEL_DIRECTORY = "nro-parcels"
"""Subdirectory of the template directory that holds downloaded parcel sets."""


@lru_cache(maxsize=1)
def parcel_catalog() -> dict:
    """Return the pinned parcel sets, keyed by set name."""
    path = Path(__file__).resolve().parents[1] / "definitions/parcel_resources.json"
    return json.loads(path.read_text())


def parcel_set_names() -> tuple[str, ...]:
    """Return the names of the packaged parcel sets."""
    return tuple(parcel_catalog())


def parcel_identity(name: str) -> dict:
    """Return the pinned record of one parcel set, for work-item identity.

    Raises:
        ValueError: ``name`` is not a packaged parcel set.
    """
    catalog = parcel_catalog()
    if name not in catalog:
        raise ValueError(
            f"Unknown parcel set {name!r}; choose from {', '.join(parcel_set_names())}"
        )
    return catalog[name]


def md5(path: Path) -> str:
    """Return the MD5 digest of a file."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "md5").hexdigest()


def parcel_path(name: str, root: Path) -> Path:
    """Return the installed file of one parcel set under the template directory ``root``."""
    return Path(root) / PARCEL_DIRECTORY / parcel_identity(name)["file"]


def parcel_images(name: str, root: Path) -> dict:
    """Load one parcel set as a binary MNI image per region, in catalog order.

    Regions may overlap. Raises FileNotFoundError when the set is not installed
    and RuntimeError when the installed file differs from its pin.
    """
    import nibabel as nib
    import numpy as np

    record = parcel_identity(name)
    path = parcel_path(name, root)
    if not path.is_file():
        raise FileNotFoundError(f"Parcel set {name} is not installed; run nro setup: {path}")
    if md5(path) != record["md5"]:
        raise RuntimeError(f"Parcel set {name} differs from its pinned download: {path}")
    if "members" in record:
        images = {}
        with zipfile.ZipFile(path) as archive:
            for member, (region, digest) in record["members"].items():
                content = archive.read(member)
                if hashlib.md5(content).hexdigest() != digest:
                    raise RuntimeError(f"Parcel {member} in {path} differs from its pin")
                if member.endswith(".gz"):
                    content = gzip.decompress(content)
                image = nib.Nifti1Image.from_bytes(content)
                data = np.asarray(image.dataobj, dtype=np.float64) > 0
                images[region] = nib.Nifti1Image(data.astype(np.uint8), image.affine)
        return images
    image = nib.load(str(path))
    labels = np.rint(np.asarray(image.dataobj, dtype=np.float64)).astype(np.int64)
    images = {}
    for label, region in record["regions"].items():
        data = labels == int(label)
        if not data.any():
            raise RuntimeError(f"Parcel set {name} has no voxels for label {label}")
        images[region] = nib.Nifti1Image(data.astype(np.uint8), image.affine)
    return images


def project_parcels(
    images: dict,
    *,
    shape: tuple[int, ...] | None = None,
    affine=None,
    surfaces: tuple[Path, ...] = (),
    anatomical_reference: Path | None = None,
    mni_to_t1w_transform: Path | None = None,
) -> dict:
    """Project binary MNI parcels onto a volume grid or onto surface meshes.

    Give ``shape`` and ``affine`` for a volume, or the ordered left and right
    ``surfaces`` for a surface; surface masks list left then right vertices.
    Give ``anatomical_reference`` and ``mni_to_t1w_transform`` for native
    spaces. A native volume is warped from MNI straight onto its own grid. A
    native surface is warped onto the T1w field of view at
    ``SURFACE_WARP_SPACING_MM`` spacing, then sampled. Volumes use
    nearest-neighbour resampling. Surfaces sample each mask
    with linear interpolation through the cortical ribbon and keep vertices
    whose value reaches 0.5.
    """
    import nibabel as nib
    import numpy as np
    from nibabel.processing import resample_from_to

    if (shape is None) == (not surfaces):
        raise ValueError("Give either a volume grid or surface meshes")
    if (anatomical_reference is None) != (mni_to_t1w_transform is None):
        raise ValueError("Native projection needs both the T1w image and the MNI-to-T1w transform")
    transform = reference = None
    if mni_to_t1w_transform is not None:
        from nitransforms import manip, resampling

        transform = manip.load(str(mni_to_t1w_transform), fmt=None)
        if surfaces:
            reference = _coarse_grid(nib.load(str(anatomical_reference)))
        else:
            reference = nib.Nifti1Image(
                np.zeros(tuple(shape), dtype=np.uint8), np.asarray(affine, dtype=np.float64)
            )
    if transform is not None:
        images = _warp_together(
            images,
            lambda image: resampling.apply(
                transform, image, reference, order=0, output_dtype=np.float64
            ),
        )
    projected = {}
    for region, image in images.items():
        if surfaces:
            from nilearn import surface

            projected[region] = np.concatenate(
                [
                    np.asarray(surface.vol_to_surf(image, str(mesh)), dtype=np.float64) >= 0.5
                    for mesh in surfaces
                ]
            )
        else:
            resampled = resample_from_to(image, (tuple(shape), np.asarray(affine)), order=0)
            projected[region] = np.asarray(resampled.dataobj).reshape(-1) > 0
    return projected


SURFACE_WARP_SPACING_MM = 2.0
"""Voxel spacing of the T1w-aligned grid that native-surface parcels are warped onto."""


def _coarse_grid(image):
    """Return an empty image covering ``image``'s field of view at the surface warp spacing."""
    import nibabel as nib
    import numpy as np

    zooms = np.asarray(image.header.get_zooms()[:3], dtype=np.float64)
    scale = SURFACE_WARP_SPACING_MM / zooms
    shape = np.maximum(1, np.ceil(np.round(np.asarray(image.shape[:3]) / scale, 6))).astype(int)
    affine = image.affine @ np.diag([*scale, 1.0])
    # Keep the first voxel's outer corner where the original grid's corner was.
    affine[:3, 3] = image.affine[:3, :3] @ ((scale - 1) / 2) + image.affine[:3, 3]
    return nib.Nifti1Image(np.zeros(tuple(shape), dtype=np.uint8), affine)


def _warp_together(images: dict, warp) -> dict:
    """Warp binary parcels with one nearest-neighbour resampling of a bit-packed image.

    Each parcel sets one bit, so overlapping parcels survive the single warp.
    Raises ValueError when the parcels lie on different grids.
    """
    import nibabel as nib
    import numpy as np

    regions = list(images)
    if len(regions) > 52:
        raise ValueError("A parcel set packs at most 52 parcels into one warp")
    first = images[regions[0]]
    packed = np.zeros(first.shape, dtype=np.float64)
    for bit, region in enumerate(regions):
        image = images[region]
        if image.shape != first.shape or not np.allclose(image.affine, first.affine):
            raise ValueError("The parcels of one set must share a grid")
        packed += np.where(np.asarray(image.dataobj) > 0, float(2**bit), 0.0)
    warped = warp(nib.Nifti1Image(packed, first.affine))
    codes = np.rint(np.asarray(warped.dataobj, dtype=np.float64)).astype(np.int64)
    return {
        region: nib.Nifti1Image(((codes >> bit) & 1).astype(np.uint8), warped.affine)
        for bit, region in enumerate(regions)
    }


def install_parcels(root: Path, download) -> None:
    """Download every pinned parcel set into ``root``, verifying existing files first.

    ``download(url, target, md5=...)`` fetches and verifies one file.
    """
    directory = Path(root) / PARCEL_DIRECTORY
    for name, record in parcel_catalog().items():
        target = directory / record["file"]
        if target.is_file() and target.stat().st_size:
            if md5(target) != record["md5"]:
                raise RuntimeError(f"Parcel set {name} differs from its pinned download: {target}")
            continue
        print(f"Downloading parcel set {name}", flush=True)
        download(record["source"], target, md5=record["md5"])
