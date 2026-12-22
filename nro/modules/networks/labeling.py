"""Heuristic functional labels for individualized network maps."""

from __future__ import annotations

import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from . import references


def _pearson(reference: np.ndarray, network: np.ndarray) -> float:
    valid = np.isfinite(reference) & np.isfinite(network)
    if int(valid.sum()) < 2:
        return -1.0
    x = np.asarray(reference[valid], dtype=np.float64)
    y = np.asarray(network[valid], dtype=np.float64)
    x -= x.mean()
    y -= y.mean()
    denominator = float(np.linalg.norm(x) * np.linalg.norm(y))
    return float(np.dot(x, y) / denominator) if denominator > 0 else -1.0


def reference_scores(
    network_maps: np.ndarray,
    reference_maps: dict[str, np.ndarray],
) -> np.ndarray:
    """Return the spatial correlation of each reference (rows) with each network (columns)."""
    networks = np.asarray(network_maps, dtype=np.float32)
    if networks.ndim != 2:
        raise ValueError("Network maps must have shape networks by brainordinates")
    rows = []
    for identifier, values in reference_maps.items():
        reference = np.asarray(values, dtype=np.float32).reshape(-1)
        if reference.shape[0] != networks.shape[1]:
            raise ValueError(
                f"Reference {identifier} has {reference.shape[0]} values; "
                f"expected {networks.shape[1]}"
            )
        rows.append([_pearson(reference, network) for network in networks])
    return np.asarray(rows, dtype=np.float64).reshape(len(reference_maps), networks.shape[0])


def max_marginals(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the one-to-one assignment and its max-marginal totals.

    The assignment pairs references (rows) with distinct networks (columns)
    to maximize the summed correlation. ``assigned[r]`` is the network given
    to reference ``r``, or -1 when there are fewer networks than references
    and ``r`` receives none. ``totals[r, n]`` is the best summed correlation
    of any one-to-one assignment that pairs ``r`` with ``n``.
    """
    from scipy.optimize import linear_sum_assignment

    scores = np.asarray(scores, dtype=np.float64)
    n_references, n_networks = scores.shape
    assigned = np.full(n_references, -1, dtype=int)
    rows, columns = linear_sum_assignment(-scores)
    assigned[rows] = columns
    totals = np.empty_like(scores)
    for reference in range(n_references):
        others = np.delete(np.arange(n_references), reference)
        for network in range(n_networks):
            rest = scores[np.ix_(others, np.delete(np.arange(n_networks), network))]
            best = 0.0
            if rest.size:
                rest_rows, rest_columns = linear_sum_assignment(-rest)
                best = float(rest[rest_rows, rest_columns].sum())
            totals[reference, network] = scores[reference, network] + best
    return assigned, totals


def rank_reference_candidates(
    network_maps: np.ndarray,
    reference_maps: dict[str, np.ndarray],
    candidates_per_reference: int,
    assignment: str = "one_to_one",
) -> list[dict[str, int | float | str]]:
    """Rank individualized maps against each projected reference map.

    References are ranked in the order of ``reference_maps``. With
    ``independent`` assignment, each reference ranks networks by correlation.
    With ``one_to_one`` assignment, rank 1 is the network that the optimal
    one-to-one assignment gives the reference, and later ranks order the
    remaining networks by max-marginal total. A reference that the assignment
    leaves without a network has no rank-1 candidate. The number of ranks is
    capped at the number of networks.
    """
    scores = reference_scores(network_maps, reference_maps)
    count = min(int(candidates_per_reference), scores.shape[1])
    if assignment == "independent":
        orders = [list(np.argsort(-row, kind="stable")[:count]) for row in scores]
        ranks = [list(range(1, len(order) + 1)) for order in orders]
    elif assignment == "one_to_one":
        assigned, totals = max_marginals(scores)
        orders, ranks = [], []
        for reference, network in enumerate(assigned):
            others = [
                int(index)
                for index in np.argsort(-totals[reference], kind="stable")
                if index != network
            ]
            if network >= 0:
                orders.append([int(network), *others][:count])
                ranks.append(list(range(1, count + 1)))
            else:
                orders.append(others[: max(count - 1, 0)])
                ranks.append(list(range(2, count + 1)))
    else:
        raise ValueError(f"Unknown network-labeling assignment: {assignment}")
    records: list[dict[str, int | float | str]] = []
    for row, identifier in enumerate(reference_maps):
        for rank, network_index in zip(ranks[row], orders[row]):
            records.append(
                {
                    "reference": identifier,
                    "candidate": f"{identifier}{rank:03d}",
                    "network": int(network_index) + 1,
                    "similarity_rank": rank,
                    "similarity_score": float(scores[row, network_index]),
                }
            )
    return records


def network_map_names(
    network_count: int,
    records: list[dict[str, int | float | str]],
) -> list[str]:
    """Build human-readable map names from numeric and candidate labels."""
    candidates: dict[int, list[str]] = {}
    for record in records:
        candidates.setdefault(int(record["network"]), []).append(str(record["candidate"]))
    return [
        f"Network {index:03d}"
        + (f" | {', '.join(candidates[index])}" if index in candidates else "")
        for index in range(1, network_count + 1)
    ]


def _write_metric(path: Path, rows: np.ndarray) -> None:
    import nibabel as nib

    arrays = [nib.gifti.GiftiDataArray(np.ascontiguousarray(row, dtype=np.float32)) for row in rows]
    nib.save(nib.GiftiImage(darrays=arrays), str(path))


def _read_rows(path: Path) -> np.ndarray:
    import nibabel as nib

    image = nib.load(str(path))
    if isinstance(image, nib.GiftiImage):
        return np.stack([np.asarray(array.data, dtype=np.float32) for array in image.darrays])
    data = np.asarray(image.dataobj, dtype=np.float32)
    return np.moveaxis(data.reshape(*data.shape[:3], -1), -1, 0)


def _with_coverage(values: np.ndarray) -> np.ndarray:
    """Append a coverage row and zero undefined values so Workbench can weight them."""
    valid = np.isfinite(values).all(axis=0)
    return np.vstack([np.where(valid, values, 0.0), valid.astype(np.float32)])


def _from_coverage(rows: np.ndarray) -> np.ndarray:
    """Undo ``_with_coverage`` after interpolation, leaving poorly covered values NaN.

    Dividing by the interpolated coverage renormalizes each value over the
    defined source vertices that contributed to it.
    """
    coverage = rows[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        values = rows[:-1] / coverage
    values[:, ~(coverage >= 0.5)] = np.nan
    return values


# Runs one command and raises when it fails, such as ``Runner.run_child``.
CommandRunner = Callable[[Sequence[str]], object]


def _resample_surface(
    run: CommandRunner,
    wb_command: str,
    values: np.ndarray,
    source_sphere: Path,
    target_sphere: Path,
    work: Path,
    name: str,
) -> np.ndarray:
    source = work / f"{name}_source.func.gii"
    target = work / f"{name}_target.func.gii"
    _write_metric(source, _with_coverage(values))
    run(
        [
            wb_command,
            "-metric-resample",
            str(source),
            str(source_sphere),
            str(target_sphere),
            "BARYCENTRIC",
            str(target),
        ]
    )
    return _from_coverage(_read_rows(target))


def _warped_surface(surface: Path, transform, output: Path) -> Path:
    """Write ``surface`` with T1w vertex coordinates moved to MNI152NLin2009cAsym.

    ``transform`` is the MNI-to-T1w transform used to resample MNI images onto
    the T1w grid, so it maps T1w points to their MNI locations.
    """
    import nibabel as nib

    image = nib.load(str(surface))
    pointset = next(
        array for array in image.darrays if array.intent == nib.nifti1.intent_codes["pointset"]
    )
    pointset.data = np.asarray(transform.map(np.asarray(pointset.data)), dtype=np.float32)
    nib.save(image, str(output))
    return output


def _surface_reference_values(
    surface_maps: dict[str, dict[str, np.ndarray]],
    brain_axis,
    *,
    space: str,
    labeling_surfaces: tuple[Path, ...],
    mni_to_t1w_transform: Path | None,
    wb_command: str,
    run: CommandRunner,
    work: Path,
) -> dict[str, np.ndarray]:
    """Carry fsaverage6 surface references onto the target CIFTI brain models.

    Surface targets receive one barycentric resampling between registration
    spheres. Volume targets receive one resampling to the participant's
    native sphere, then a ribbon-constrained mapping from vertices to voxels
    between the white and pial surfaces.
    """
    import nibabel as nib

    from nro.engine.templates import find_fsaverage_surface

    identifiers = tuple(surface_maps)
    hemispheres = ("L", "R")
    native = space not in {"fsaverage", "fsaverage6"}
    if native and len(labeling_surfaces) != 6:
        raise ValueError(
            f"space-{space} reference projection requires white, pial, and registration-"
            "sphere surfaces for both hemispheres"
        )
    template_sphere = {
        hemisphere: find_fsaverage_surface(
            hemi=hemisphere, surface="sphere", n_vertices=references.FSAVERAGE6_VERTICES
        )
        for hemisphere in hemispheres
    }
    atlas = {
        hemisphere: np.stack([surface_maps[identifier][hemisphere] for identifier in identifiers])
        for hemisphere in hemispheres
    }

    def native_values(hemisphere: str) -> np.ndarray:
        index = hemispheres.index(hemisphere)
        return _resample_surface(
            run,
            wb_command,
            atlas[hemisphere],
            template_sphere[hemisphere],
            labeling_surfaces[4 + index],
            work,
            f"native_hemi-{hemisphere}",
        )

    if space in {"T1w", "MNI152NLin2009cAsym"}:
        if brain_axis.affine is None or brain_axis.volume_shape is None:
            raise ValueError("Volumetric CIFTI brain model lacks its volume grid")
        grid = work / "grid.nii.gz"
        nib.save(
            nib.Nifti1Image(np.zeros(brain_axis.volume_shape, dtype=np.float32), brain_axis.affine),
            str(grid),
        )
        transform = None
        if space != "T1w":
            if mni_to_t1w_transform is None:
                raise ValueError(f"space-{space} reference projection requires MNI-to-T1w")
            from nitransforms import manip

            transform = manip.load(str(mni_to_t1w_transform), fmt=None)
        total = None
        for index, hemisphere in enumerate(hemispheres):
            white, pial = labeling_surfaces[index], labeling_surfaces[2 + index]
            if transform is not None:
                white = _warped_surface(
                    white, transform, work / f"white_hemi-{hemisphere}.surf.gii"
                )
                pial = _warped_surface(pial, transform, work / f"pial_hemi-{hemisphere}.surf.gii")
            metric = work / f"ribbon_hemi-{hemisphere}.func.gii"
            volume = work / f"ribbon_hemi-{hemisphere}.nii.gz"
            _write_metric(metric, _with_coverage(native_values(hemisphere)))
            run(
                [
                    wb_command,
                    "-metric-to-volume-mapping",
                    str(metric),
                    str(white),
                    str(grid),
                    str(volume),
                    "-ribbon-constrained",
                    str(white),
                    str(pial),
                ]
            )
            rows = _read_rows(volume)
            total = rows if total is None else total + rows
        assert total is not None
        values = _from_coverage(total)
        voxels = np.asarray(brain_axis.voxel, dtype=int)
        return {
            identifier: values[row, voxels[:, 0], voxels[:, 1], voxels[:, 2]]
            for row, identifier in enumerate(identifiers)
        }

    structures = {
        "CIFTI_STRUCTURE_CORTEX_LEFT": "L",
        "CIFTI_STRUCTURE_CORTEX_RIGHT": "R",
    }
    pieces: list[np.ndarray] = []
    for structure, structure_slice, _structure_axis in brain_axis.iter_structures():
        try:
            hemisphere = structures[structure]
        except KeyError as error:
            raise ValueError(
                f"Unsupported surface brain structure for reference labeling: {structure}"
            ) from error
        vertices = int(brain_axis.nvertices[structure])
        if native:
            values = native_values(hemisphere)
        elif vertices == references.FSAVERAGE6_VERTICES:
            values = atlas[hemisphere]
        else:
            values = _resample_surface(
                run,
                wb_command,
                atlas[hemisphere],
                template_sphere[hemisphere],
                find_fsaverage_surface(hemi=hemisphere, surface="sphere", n_vertices=vertices),
                work,
                f"template_hemi-{hemisphere}",
            )
        if values.shape[1] != vertices:
            raise ValueError(
                f"Projected hemisphere-{hemisphere} references have {values.shape[1]} vertices; "
                f"the CIFTI surface has {vertices}"
            )
        pieces.append(values[:, np.asarray(brain_axis.vertex[structure_slice], dtype=int)])
    values = np.concatenate(pieces, axis=1)
    return {identifier: values[row] for row, identifier in enumerate(identifiers)}


def _volume_reference_values(
    atlases: tuple[references.ReferenceAtlas, ...],
    brain_axis,
    *,
    space: str,
    source_surfaces: tuple[Path, ...],
    anatomical_reference: Path | None,
    mni_to_t1w_transform: Path | None,
) -> dict[str, np.ndarray]:
    """Resample MNI reference volumes onto the target CIFTI brain models."""
    import nibabel as nib
    from nilearn import image, surface

    target_image = None
    transform = None
    resampling = None
    if space in {"T1w", "fsnative"}:
        if anatomical_reference is None or mni_to_t1w_transform is None:
            raise ValueError(f"space-{space} reference projection requires MNI-to-T1w provenance")
        target_image = nib.load(str(anatomical_reference))
        try:
            from nitransforms import manip, resampling
        except ImportError as error:  # pragma: no cover - production environment dependency
            raise RuntimeError(
                "nitransforms is required to project network-labeling atlases to native space"
            ) from error
        # ANTs composite HDF5 and X5 are different formats despite sharing the
        # same container type. Let nitransforms dispatch from the filename.
        transform = manip.load(str(mni_to_t1w_transform), fmt=None)

    projected: dict[str, np.ndarray] = {}
    for atlas in atlases:
        atlas_image = nib.load(str(atlas.path))
        if target_image is not None:
            assert transform is not None and resampling is not None
            atlas_image = resampling.apply(transform, atlas_image, target_image)

        if source_surfaces:
            if len(source_surfaces) != 2:
                raise ValueError("Reference projection requires ordered left/right surfaces")
            values: list[np.ndarray] = []
            surface_by_structure = {
                "CIFTI_STRUCTURE_CORTEX_LEFT": source_surfaces[0],
                "CIFTI_STRUCTURE_CORTEX_RIGHT": source_surfaces[1],
            }
            for structure, structure_slice, _structure_axis in brain_axis.iter_structures():
                try:
                    mesh = surface_by_structure[structure]
                except KeyError as error:
                    raise ValueError(
                        f"Unsupported surface brain structure for reference labeling: {structure}"
                    ) from error
                sampled = np.asarray(surface.vol_to_surf(atlas_image, mesh), dtype=np.float32)
                values.append(sampled[np.asarray(brain_axis.vertex[structure_slice], dtype=int)])
            projected[atlas.identifier] = np.concatenate(values)
        else:
            if brain_axis.affine is None or brain_axis.volume_shape is None:
                raise ValueError("Volumetric CIFTI brain model lacks its volume grid")
            template = nib.Nifti1Image(
                np.zeros(brain_axis.volume_shape, dtype=np.float32),
                brain_axis.affine,
            )
            resampled = image.resample_to_img(
                atlas_image,
                template,
                interpolation="continuous",
                force_resample=True,
                copy_header=True,
            )
            data = np.asarray(resampled.dataobj, dtype=np.float32)
            voxels = np.asarray(brain_axis.voxel, dtype=int)
            projected[atlas.identifier] = data[voxels[:, 0], voxels[:, 1], voxels[:, 2]]
    return projected


def project_references_to_cifti(
    reference_dlabel: Path,
    *,
    space: str,
    source_surfaces: tuple[Path, ...],
    anatomical_reference: Path | None,
    mni_to_t1w_transform: Path | None,
    labeling_surfaces: tuple[Path, ...] = (),
    wb_command: str | None = None,
    run_command: CommandRunner | None = None,
    work_directory: Path | None = None,
    identifiers: tuple[str, ...] = references.DEFAULT_REFERENCE_IDENTIFIERS,
) -> dict[str, np.ndarray]:
    """Project the selected references onto a CIFTI brain-model axis.

    Surface references come from the packaged fsaverage6 atlas, and volume
    references are MNI images. ``labeling_surfaces`` orders the native left
    and right white, pial, and registration-sphere surfaces, in that order.
    Surface references need ``wb_command`` and ``run_command``, which runs one
    Workbench command and raises when it fails. The result follows the order
    of ``identifiers``.
    """
    import nibabel as nib

    cifti = nib.load(str(reference_dlabel))
    brain_axis = cifti.header.get_axis(1)
    if not isinstance(brain_axis, nib.cifti2.BrainModelAxis):
        raise ValueError(f"Expected CIFTI brain-model axis: {reference_dlabel}")
    atlases = references.reference_atlases(identifiers)
    surface_atlases = tuple(atlas for atlas in atlases if atlas.kind == "surface")
    volume_atlases = tuple(atlas for atlas in atlases if atlas.kind == "volume")
    projected: dict[str, np.ndarray] = {}
    if surface_atlases:
        if wb_command is None or run_command is None:
            raise ValueError("Surface reference projection requires Connectome Workbench")
        from nro.engine.workbench import resolve_workbench_command

        wb_command = resolve_workbench_command(wb_command)
        if work_directory is not None:
            work_directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix="network_references_", dir=work_directory
        ) as directory:
            projected.update(
                _surface_reference_values(
                    references.surface_reference_maps(
                        atlas.identifier for atlas in surface_atlases
                    ),
                    brain_axis,
                    space=space,
                    labeling_surfaces=labeling_surfaces,
                    mni_to_t1w_transform=mni_to_t1w_transform,
                    wb_command=wb_command,
                    run=run_command,
                    work=Path(directory),
                )
            )
    if volume_atlases:
        projected.update(
            _volume_reference_values(
                volume_atlases,
                brain_axis,
                space=space,
                source_surfaces=source_surfaces,
                anatomical_reference=anatomical_reference,
                mni_to_t1w_transform=mni_to_t1w_transform,
            )
        )
    return {atlas.identifier: projected[atlas.identifier] for atlas in atlases}
