"""Temporal signal-to-noise estimates for one run and their subject average."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from nro.engine.confound_columns import select_columns
from nro.engine.images import load_surface_timeseries
from nro.engine.io import atomic_output_path


def temporal_mask(
    confounds: Path | None, pattern: str | None, frames: int
) -> tuple[np.ndarray, list[str]]:
    """Return the frames kept for estimation and the outlier columns that excluded others.

    A frame is excluded when any confound column that ``pattern`` matches is
    nonzero there. Without a pattern every frame is kept.
    """
    if pattern is None:
        return np.ones(frames, dtype=bool), []
    if confounds is None or not confounds.is_file():
        raise FileNotFoundError(f"Missing confounds table for the temporal mask: {confounds}")
    table = pd.read_csv(confounds, sep="\t")
    if len(table) != frames:
        raise ValueError(
            f"Confounds table has {len(table)} rows but the run has {frames} frames: {confounds}"
        )
    columns = select_columns(pattern, table.columns)
    if not columns:
        return np.ones(frames, dtype=bool), []
    flagged = table[columns].fillna(0).to_numpy(dtype=float) != 0
    return ~flagged.any(axis=1), columns


def polynomial_basis(retained: np.ndarray, order: int) -> np.ndarray:
    """Return Legendre polynomials through ``order`` at the retained frame times."""
    frames = retained.size
    time = np.linspace(-1.0, 1.0, frames) if frames > 1 else np.zeros(1)
    basis = np.polynomial.legendre.legvander(time, order)
    return basis[retained]


def tsnr_map(data: np.ndarray, retained: np.ndarray, detrend_order: int) -> np.ndarray:
    """Return the temporal mean divided by the detrended temporal standard deviation.

    ``data`` is time by location. Only retained frames enter the estimate. The
    standard deviation uses the residual degrees of freedom left after fitting
    the polynomial trend. Locations with a nonpositive mean or zero residual
    variance receive zero; residual deviation below float32 rounding of the
    mean counts as zero.
    """
    values = np.asarray(data, dtype=np.float64)[retained]
    basis = polynomial_basis(retained, detrend_order)
    dof = values.shape[0] - basis.shape[1]
    if dof < 1:
        raise ValueError("The temporal mask leaves no residual degrees of freedom")
    coefficients, *_ = np.linalg.lstsq(basis, values, rcond=None)
    residual = values - basis @ coefficients
    deviation = np.sqrt(np.sum(residual**2, axis=0) / dof)
    mean = values.mean(axis=0)
    result = np.zeros(values.shape[1], dtype=np.float64)
    # Residual variance at the level of float32 rounding is a constant signal.
    floor = np.finfo(np.float32).eps * np.abs(mean)
    defined = (mean > 0) & (deviation > floor) & np.isfinite(mean) & np.isfinite(deviation)
    result[defined] = mean[defined] / deviation[defined]
    return result.astype(np.float32)


def load_run(images: tuple[Path, ...]) -> np.ndarray:
    """Load a run as time by location data.

    Surface runs are a left and a right GIFTI; a volume run is one 4D NIfTI.
    """
    if images[0].name.endswith(".gii"):
        data = load_surface_timeseries(images)
        sizes = tuple(_vertex_count(nib.load(str(path))) for path in images)
        if sum(sizes) != data.shape[1]:
            raise ValueError(f"Surface vertex counts do not match the loaded run: {images}")
        return data
    image = nib.load(str(images[0]))
    if len(image.shape) != 4:
        raise ValueError(f"Functional volume must be four-dimensional: {images[0]}")
    values = np.asarray(image.dataobj, dtype=np.float32)
    return values.reshape(-1, values.shape[3]).T


def write_maps(values: np.ndarray, templates: tuple[Path, ...], outputs: tuple[Path, ...]) -> None:
    """Write one map per output, split across hemispheres for surface templates."""
    if templates[0].name.endswith(".gii"):
        offset = 0
        for template, output in zip(templates, outputs, strict=True):
            source = nib.load(str(template))
            size = _vertex_count(source)
            array = nib.gifti.GiftiDataArray(
                np.asarray(values[offset : offset + size], dtype=np.float32),
                intent="NIFTI_INTENT_NONE",
                datatype="NIFTI_TYPE_FLOAT32",
                meta={"Name": "tSNR"},
            )
            image = nib.gifti.GiftiImage(meta=source.meta, darrays=[array])
            with atomic_output_path(output) as staged:
                nib.save(image, str(staged))
            offset += size
        if offset != values.size:
            raise ValueError("Map size does not match the surface templates")
        return
    reference = nib.load(str(templates[0]))
    volume = np.asarray(values, dtype=np.float32).reshape(reference.shape[:3])
    header = reference.header.copy()
    header.set_data_dtype(np.float32)
    header.set_data_shape(reference.shape[:3])
    with atomic_output_path(outputs[0]) as staged:
        nib.save(nib.Nifti1Image(volume, reference.affine, header), str(staged))


def _vertex_count(image) -> int:
    darrays = image.darrays
    shape = np.asarray(darrays[0].data).shape
    return int(shape[0]) if len(darrays) > 1 or len(shape) == 1 else int(max(shape))


def load_map(paths: tuple[Path, ...]) -> np.ndarray:
    """Read a map written by `write_maps` as one vector."""
    if paths[0].name.endswith(".gii"):
        return np.concatenate(
            [np.asarray(nib.load(str(path)).darrays[0].data, dtype=np.float32) for path in paths]
        )
    return np.asarray(nib.load(str(paths[0])).dataobj, dtype=np.float32).reshape(-1)


def summarize(values: np.ndarray) -> dict[str, float | int]:
    """Summarize a map over the locations where tSNR is defined."""
    defined = values[values > 0]
    if not defined.size:
        return {"defined_locations": 0, "median": 0.0, "mean": 0.0}
    return {
        "defined_locations": int(defined.size),
        "median": float(np.median(defined)),
        "mean": float(np.mean(defined)),
    }
