from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import yaml

from nro.engine.bids import BidsRun
from nro.engine.io import read_public_json
from nro.engine.scenes import public_manifest_paths
from nro.modules.tsnr.compute import temporal_mask, tsnr_map
from nro.modules.tsnr.contract import run_output_paths, tsnr_output_paths, work_item_prefix
from nro.modules.tsnr.module import build_module, functional_paths
from nro.viz.catalog import build_layers
from nro.viz.data import layer_map

CONFIG = {
    "markup": None,
    "input_filter": {},
    "temporal_mask_regex": ".*outlier.*",
    "detrend_order": 2,
    "minimum_retained_frames": 20,
    "overwrite": False,
    "container": {},
    "wb_command": "wb_command",
}
FRAMES = 60
VERTICES = 12


def test_tsnr_ignores_censored_frames_and_polynomial_drift() -> None:
    rng = np.random.default_rng(0)
    time = np.linspace(-1, 1, FRAMES)
    noise = rng.standard_normal((FRAMES, 3))
    data = 100 + 30 * time[:, None] + 5 * time[:, None] ** 2 + noise
    data[10] += 1e4
    retained = np.ones(FRAMES, dtype=bool)
    retained[10] = False

    result = tsnr_map(data, retained, 2)

    kept = data[retained]
    basis = np.polynomial.legendre.legvander(time, 2)[retained]
    residual = kept - basis @ np.linalg.lstsq(basis, kept, rcond=None)[0]
    expected = kept.mean(axis=0) / np.sqrt((residual**2).sum(axis=0) / (kept.shape[0] - 3))
    np.testing.assert_allclose(result, expected, rtol=1e-5)
    assert np.all(result > 50)


def test_tsnr_is_zero_where_mean_or_variance_vanishes() -> None:
    data = np.column_stack([np.zeros(FRAMES), np.full(FRAMES, 5.0), -1 - np.arange(FRAMES)])
    assert tsnr_map(data, np.ones(FRAMES, dtype=bool), 1).tolist() == [0.0, 0.0, 0.0]


def test_temporal_mask_uses_matching_outlier_columns(tmp_path: Path) -> None:
    confounds = tmp_path / "confounds.tsv"
    table = pd.DataFrame(
        {"motion_outlier00": 0, "motion_outlier01": 0, "trans_x": 1.0}, index=range(5)
    )
    table.loc[1, "motion_outlier00"] = 1
    table.loc[3, "motion_outlier01"] = 1
    table.to_csv(confounds, sep="\t", index=False)

    retained, columns = temporal_mask(confounds, ".*outlier.*", 5)

    assert retained.tolist() == [True, False, True, False, True]
    assert columns == ["motion_outlier00", "motion_outlier01"]
    assert temporal_mask(None, None, 5)[0].all()
    with pytest.raises(ValueError, match="rows"):
        temporal_mask(confounds, ".*outlier.*", 6)


def _run(project: Path, number: int) -> BidsRun:
    path = project / "sub-01" / "func" / f"sub-01_task-rest_run-{number}_bold.nii.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    return BidsRun(
        participant="01",
        session=None,
        path=path,
        stem=f"sub-01_task-rest_run-{number}",
        entities={"task": "rest", "run": str(number)},
    )


def _write_func(project: Path, run: BidsRun, space: str, scale: float, outliers=()) -> None:
    rng = np.random.default_rng(int(run.entities["run"]))
    paths = functional_paths(project, "main", run, space)
    paths[0].parent.mkdir(parents=True, exist_ok=True)
    if space == "fsnative":
        for hemi, path in zip("LR", paths, strict=True):
            series = 100 + scale * rng.standard_normal((FRAMES, VERTICES)).astype(np.float32)
            image = nib.gifti.GiftiImage(
                meta=nib.gifti.GiftiMetaData(
                    {"AnatomicalStructurePrimary": f"Cortex{'Left' if hemi == 'L' else 'Right'}"}
                ),
                darrays=[nib.gifti.GiftiDataArray(row) for row in series],
            )
            nib.save(image, str(path))
    else:
        series = 100 + scale * rng.standard_normal((3, 3, 2, FRAMES)).astype(np.float32)
        series[0, 0, 0] = 0
        nib.save(nib.Nifti1Image(series, np.eye(4)), str(paths[0]))
    table = pd.DataFrame({"motion_outlier00": np.zeros(FRAMES, dtype=int)})
    for frame in outliers:
        table.loc[frame, "motion_outlier00"] = 1
    table.to_csv(
        paths[0].parent / f"{run.stem}_desc-confounds_timeseries.tsv", sep="\t", index=False
    )


def _execute(tmp_path: Path, space: str, runs: tuple[BidsRun, ...], **config):
    runner, subject = build_module(
        runs=runs,
        participant="01",
        project_root=tmp_path / "demo",
        func_id="main",
        anat_id="main",
        config_id="main",
        config={**CONFIG, **config},
        space=space,
        smoothing=0,
        work_root=tmp_path / "work",
    )
    runner.execute_graph()
    return subject


def test_surface_graph_maps_runs_averages_subject_and_exposes_viewer_layers(
    tmp_path: Path,
) -> None:
    project = tmp_path / "demo"
    runs = (_run(project, 1), _run(project, 2), _run(project, 3))
    _write_func(project, runs[0], "fsnative", 1.0, outliers=(4, 9))
    _write_func(project, runs[1], "fsnative", 4.0)
    _write_func(project, runs[2], "fsnative", 1.0, outliers=range(FRAMES - 10))

    subject = _execute(tmp_path, "fsnative", runs)

    root = project / "derivatives" / "nro" / "tsnr" / "main" / "sub-01"
    prefix = work_item_prefix("01", "fsnative", 0)
    assert subject == tsnr_output_paths(root, prefix, "fsnative")
    first, second, sparse = (run_output_paths(root, prefix, run.stem, "fsnative") for run in runs)
    assert first["tsnr_L"].name == (
        "sub-01_space-fsnative_smoothing-0mm_node-run_task-rest_run-1_hemi-L_stat-tsnr.shape.gii"
    )
    summary = json.loads(first["summary"].read_text())
    assert summary["defined"] and summary["retained_frames"] == FRAMES - 2
    assert summary["temporal_mask_columns"] == ["motion_outlier00"]
    assert not json.loads(sparse["summary"].read_text())["defined"]

    left = [
        np.asarray(nib.load(str(paths["tsnr_L"])).darrays[0].data)
        for paths in (first, second, sparse)
    ]
    assert np.all(left[0] > left[1] * 2)
    assert not left[2].any()
    average = np.asarray(nib.load(str(subject["tsnr_L"])).darrays[0].data)
    np.testing.assert_allclose(average, (left[0] + left[1]) / 2, rtol=1e-6)

    manifest = yaml.safe_load(subject["manifest"].read_text())
    assert manifest["subject"]["defined_runs"] == 2
    assert manifest["runs"] == [run.stem for run in runs]
    index = read_public_json(subject["index"])
    assert index["complete"] and index["target_manifest"] == str(subject["manifest"])

    viewable = public_manifest_paths("tsnr", subject["manifest"])
    layers = build_layers([("tsnr", path, "fsnative") for path in viewable], "01")
    assert [layer.label for layer in layers] == [
        "smoothing-0mm node-subject stat-tsnr",
        *(f"smoothing-0mm node-run task-rest run-{run} stat-tsnr" for run in (1, 2, 3)),
    ]
    assert all(layer.kind == "metric" for layer in layers)
    assert layers[0].vertex_counts == {"L": VERTICES, "R": VERTICES}
    np.testing.assert_allclose(layer_map(layers[0], 0)["L"], average)


def test_volume_graph_is_fresh_on_rerun(tmp_path: Path) -> None:
    project = tmp_path / "demo"
    runs = (_run(project, 1),)
    _write_func(project, runs[0], "T1w", 2.0)

    subject = _execute(tmp_path, "T1w", runs, temporal_mask_regex=None)
    image = nib.load(str(subject["tsnr"]))
    assert image.shape == (3, 3, 2)
    values = np.asarray(image.dataobj)
    assert values[0, 0, 0] == 0 and np.all(values.reshape(-1)[1:] > 10)
    written = subject["manifest"].stat().st_mtime_ns

    _execute(tmp_path, "T1w", runs, temporal_mask_regex=None)
    assert subject["manifest"].stat().st_mtime_ns == written
