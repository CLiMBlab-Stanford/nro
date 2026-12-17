"""Declare Gaussian smoothing of functional runs for module runners."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter

from nro.engine.io import atomic_output_path
from nro.orchestration.runner_graph import Step


def create_smoothing_step(
    source: Path,
    output: Path,
    *,
    smoothing: int,
    surface: Path | None,
    wb_command: str,
    run_command,
    overwrite: bool,
) -> Step:
    """Declare Euclidean volume or Workbench geodesic surface smoothing.

    ``smoothing`` is the FWHM in millimeters. A GIFTI source needs the
    ``surface`` it lies on and is smoothed with ``wb_command -metric-smoothing``
    through ``run_command``. A NIfTI source is smoothed in Python on its voxel
    grid, which must be orthogonal.
    """

    def action() -> None:
        with atomic_output_path(output) as staged:
            if surface is not None:
                run_command(
                    [
                        wb_command,
                        "-metric-smoothing",
                        str(surface),
                        str(source),
                        str(smoothing),
                        str(staged),
                        "-fwhm",
                    ]
                )
            else:
                image = nib.load(str(source))
                axes = image.affine[:3, :3]
                spacing = np.linalg.norm(axes, axis=0)
                if not np.allclose((axes / spacing).T @ (axes / spacing), np.eye(3), atol=1e-4):
                    raise ValueError("Euclidean smoothing requires an orthogonal voxel grid")
                sigma = smoothing / np.sqrt(8 * np.log(2)) / spacing
                values = gaussian_filter(
                    np.asarray(image.dataobj, dtype=np.float32), (*sigma, 0), mode="constant"
                )
                nib.save(nib.Nifti1Image(values, image.affine, image.header), staged)

    return Step.python(
        name=f"Smooth {source.name}",
        inputs=(source, *((surface,) if surface else ())),
        outputs=(output,),
        action=action,
        force=overwrite,
    )
