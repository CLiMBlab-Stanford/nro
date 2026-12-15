from __future__ import annotations

import json
import logging
from itertools import count
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import yaml
from nibabel.gifti import GiftiDataArray, GiftiImage

from nro.engine.image_paths import sidecar_json_path
from nro.engine.low_rank import fit_low_rank_correlation, pseudo_timeseries_block
from nro.modules.isc.config import (
    InclusionConfig,
    InputsConfig,
    LowRankConfig,
    ModuleConfig,
    OutputConfig,
)
from nro.modules.isc.contract import validate_isc_manifest
from nro.modules.isc.events import events_identity
from nro.modules.isc.module import build_module
from nro.orchestration.runner import Runner


def _standardize(data: np.ndarray) -> np.ndarray:
    centered = data - data.mean(axis=0)
    norm = np.sqrt(np.sum(centered * centered, axis=0))
    return centered / np.where(norm > 0, norm, 1.0)


def test_temporal_factor_reconstructs_standardized_low_rank_data() -> None:
    random = np.random.default_rng(5)
    data = (random.normal(size=(40, 3)) @ random.normal(size=(3, 9))).astype(np.float32)

    def blocks():
        yield data[:17]
        yield data[17:]

    fit = fit_low_rank_correlation(
        blocks,
        n_locations=9,
        dimensions=4,
        oversampling=3,
        power_iterations=1,
        random_seed=2,
        temporal_factor=True,
    )
    pseudo = pseudo_timeseries_block(fit, 0, 9)
    q = fit.temporal_factor

    assert q.shape == (40, fit.dimensions + 1)
    np.testing.assert_allclose(q @ pseudo, _standardize(data.astype(np.float64)), atol=2e-5)
    # The factor reconstructs the published low-rank correlation exactly.
    np.testing.assert_allclose(
        (q @ pseudo).T @ (q @ pseudo), np.cov(pseudo, rowvar=False), atol=2e-5
    )


def test_temporal_factor_is_optional_and_leaves_the_spatial_fit_unchanged() -> None:
    data = np.random.default_rng(8).normal(size=(12, 5)).astype(np.float32)

    def fit(temporal: bool):
        return fit_low_rank_correlation(
            lambda: iter([data]),
            n_locations=5,
            dimensions=2,
            oversampling=2,
            power_iterations=1,
            random_seed=3,
            temporal_factor=temporal,
        )

    plain, accumulated = fit(False), fit(True)

    assert plain.temporal_factor is None
    np.testing.assert_array_equal(
        pseudo_timeseries_block(plain, 0, 5), pseudo_timeseries_block(accumulated, 0, 5)
    )


def _events(path: Path, rows: list[tuple[float, float, str, str]]) -> Path:
    lines = ["onset\tduration\ttrial_type\tstim_file"]
    lines.extend(f"{onset}\t{duration}\t{kind}\t{stim}" for onset, duration, kind, stim in rows)
    path.write_text("\n".join(lines) + "\n")
    return path


def _identity(path: Path):
    return events_identity(
        path, stimulus_columns=("trial_type", "stim_file"), timing_resolution_seconds=0.01
    )


def test_events_fingerprint_ignores_a_constant_onset_shift(tmp_path: Path) -> None:
    rows = [(2.0, 10.0, "movie", "clip1.mp4"), (12.0, 8.5, "movie", "clip2.mp4")]
    original = _identity(_events(tmp_path / "a_events.tsv", rows))
    shifted = _identity(
        _events(
            tmp_path / "b_events.tsv",
            [(onset + 3.3, duration, kind, stim) for onset, duration, kind, stim in reversed(rows)],
        )
    )

    assert original.fingerprint == shifted.fingerprint
    assert shifted.offset_seconds - original.offset_seconds == pytest.approx(3.3)
    assert original.offset_seconds == 2.0


def test_events_fingerprint_distinguishes_stimuli_and_rounds_timing(tmp_path: Path) -> None:
    rows = [(0.0, 10.0, "movie", "clip1.mp4"), (10.0, 10.0, "movie", "clip2.mp4")]
    reference = _identity(_events(tmp_path / "a_events.tsv", rows))
    other = _identity(
        _events(tmp_path / "b_events.tsv", [rows[0], (10.0, 10.0, "movie", "clip3.mp4")])
    )
    jittered = _identity(
        _events(tmp_path / "c_events.tsv", [rows[0], (10.001, 10.002, "movie", "clip2.mp4")])
    )

    assert reference.fingerprint != other.fingerprint
    assert reference.fingerprint == jittered.fingerprint


def test_events_fingerprint_treats_a_missing_stimulus_column_as_empty(tmp_path: Path) -> None:
    without = tmp_path / "a_events.tsv"
    without.write_text("onset\tduration\ttrial_type\n1\t2\tmovie\n")
    empty = tmp_path / "b_events.tsv"
    empty.write_text("onset\tduration\ttrial_type\tstim_file\n1\t2\tmovie\tn/a\n")
    labelled = tmp_path / "c_events.tsv"
    labelled.write_text("onset\tduration\ttrial_type\tstim_file\n1\t2\tmovie\tclip.mp4\n")

    assert _identity(without).fingerprint == _identity(empty).fingerprint
    assert _identity(without).fingerprint != _identity(labelled).fingerprint


def _sidecar(path: Path, mask: Path, *, frames: int, retained: int, algebraic_rank: int) -> None:
    sidecar_json_path(path).write_text(
        json.dumps(
            {
                "RepetitionTime": 2.0,
                "Cleaning": {
                    "CleaningDefined": True,
                    "TotalFrames": frames,
                    "RetainedFrames": retained,
                    "CensoredFraction": 1.0 - retained / frames,
                    "ResidualDesignDegreesOfFreedom": retained,
                    "AlgebraicTemporalRank": algebraic_rank,
                    "TemporalMaskFile": str(mask),
                    "TemporalMaskRegex": ".*outlier.*",
                    "QualityControl": {
                        "ParticipationRatioEffectiveTemporalRank": float(retained),
                        "DominantTemporalVarianceFraction": 0.4,
                    },
                },
            }
        )
    )


FRAMES = 20
VERTICES = 6


def _surface_runs(tmp_path: Path, censored: tuple[tuple[int, ...], ...]):
    """Write rank-2 surface runs and return their files, masks, and source data."""

    random = np.random.default_rng(11)
    spatial = random.normal(size=(2, 2 * VERTICES))
    runs, masks, data = [], [], []
    for index, censored_frames in enumerate(censored):
        values = (random.normal(size=(FRAMES, 2)) @ spatial).astype(np.float32)
        data.append(values)
        outliers = np.zeros(FRAMES, dtype=int)
        outliers[list(censored_frames)] = 1
        mask = tmp_path / f"run-{index}_desc-confounds_timeseries.tsv"
        mask.write_text("motion_outlier00\n" + "".join(f"{value}\n" for value in outliers))
        masks.append(mask)
        pair = []
        for hemi, columns in (("L", slice(0, VERTICES)), ("R", slice(VERTICES, None))):
            path = tmp_path / f"run-{index}_hemi-{hemi}_desc-clean_bold.func.gii"
            nib.save(GiftiImage(darrays=[GiftiDataArray(row[columns]) for row in values]), path)
            _sidecar(
                path,
                mask,
                frames=FRAMES,
                retained=FRAMES - len(censored_frames),
                algebraic_rank=10 + 5 * index,
            )
            pair.append(path)
        runs.append(tuple(pair))
    return tuple(runs), tuple(masks), data


def _execute(cfg: ModuleConfig) -> dict[str, Path]:
    runner = Runner(
        module_name="isc",
        container=None,
        binds=(),
        logger=logging.getLogger("isc-test"),
        next_step=count(1).__next__,
    )
    result = build_module(cfg, runner)
    with runner.run_context():
        runner.execute()
    return result


def test_surface_module_publishes_factors_that_reconstruct_each_run(tmp_path: Path) -> None:
    censored = ((3, 4), (0,))
    runs, masks, data = _surface_runs(tmp_path, censored)
    events = _events(tmp_path / "sub-01_task-movie_run-1_events.tsv", [(4.0, 30.0, "movie", "a")])
    stems = ("sub-01_task-movie_run-1", "sub-01_task-movie_run-2")
    cfg = ModuleConfig(
        InputsConfig(
            functional=runs,
            temporal_masks=masks,
            run_stems=stems,
            run_entities=tuple({"task": "movie", "run": str(index + 1)} for index in range(2)),
            events=(events, None),
            domain="surface",
            space="fsnative",
            smoothing_mm=2,
        ),
        OutputConfig(tmp_path / "out", tmp_path / "work", "sub-01_space-fsnative_smoothing-2mm"),
        definition="movie",
        tasks=("movie",),
        inclusion=InclusionConfig(2, 0.5, 0, 0.0, 1.0, 2, 4),
        low_rank_options=LowRankConfig(6, 4, 1),
        weighting="precision",
    )

    result = _execute(cfg)

    manifest = yaml.safe_load(result["manifest"].read_text())
    validate_isc_manifest(manifest)
    spatial = nib.load(str(result["spatial_factor"]))
    dimensions = manifest["low_rank"]["dimensions"]
    assert spatial.shape == (dimensions + 1, 2 * VERTICES)
    pseudo = np.asarray(spatial.dataobj, dtype=np.float64)
    included = manifest["functional_runs"]["included"]
    assert [record["stem"] for record in included] == list(stems)
    assert manifest["tasks"] == ["movie"]
    assert manifest["weighting"] == "precision"

    reconstructed = []
    for record, values, censored_frames in zip(included, data, censored):
        table_path = Path(record["temporal_factor"])
        assert table_path.name == (
            f"{record['stem']}_space-fsnative_smoothing-2mm_desc-iscTemporal_timeseries.tsv"
        )
        table = pd.read_csv(table_path, sep="\t")
        components = [f"component_{index:03d}" for index in range(dimensions + 1)]
        assert list(table.columns) == ["retained", *components]
        assert len(table) == FRAMES
        retained = np.ones(FRAMES, dtype=bool)
        retained[list(censored_frames)] = False
        np.testing.assert_array_equal(table["retained"].to_numpy(), retained.astype(int))
        assert table.loc[~retained, components].isna().all().all()
        assert not table.loc[retained, components].isna().any().any()

        q = table.loc[retained, components].to_numpy()
        expected = _standardize(values[retained].astype(np.float64))
        np.testing.assert_allclose(q @ pseudo, expected, atol=1e-4)
        reconstructed.append(np.sqrt(record["normalized_weight"]) * (q @ pseudo))

        sidecar = json.loads(Path(record["temporal_factor_sidecar"]).read_text())
        assert sidecar["RunStem"] == record["stem"]
        assert sidecar["RepetitionTime"] == 2.0
        assert sidecar["NormalizedWeight"] == record["normalized_weight"]
        assert sidecar["StimulusColumns"] == ["trial_type", "stim_file"]
        assert sidecar["TimingResolutionSeconds"] == 0.01
        assert set(components) <= set(sidecar)

    first, second = included
    assert first["events_fingerprint"].startswith("sha256:")
    assert first["events_offset_seconds"] == 4.0
    assert second["events_fingerprint"] is None
    assert second["events_offset_seconds"] is None
    assert first["normalized_weight"] != second["normalized_weight"]

    # Reweighted, the reconstruction reproduces the published low-rank correlation.
    weighted = np.concatenate(reconstructed)
    np.testing.assert_allclose(weighted.T @ weighted, np.cov(pseudo, rowvar=False), atol=1e-4)


def test_volume_module_publishes_a_nifti_spatial_factor(tmp_path: Path) -> None:
    random = np.random.default_rng(4)
    runs, masks = [], []
    for index in range(2):
        mask = tmp_path / f"run-{index}_desc-confounds_timeseries.tsv"
        mask.write_text("motion_outlier00\n" + "0\n" * 8)
        path = tmp_path / f"run-{index}_desc-clean_bold.nii.gz"
        nib.save(
            nib.Nifti1Image(random.normal(size=(2, 2, 2, 8)).astype(np.float32), np.eye(4)), path
        )
        _sidecar(path, mask, frames=8, retained=8, algebraic_rank=8)
        runs.append((path,))
        masks.append(mask)
    cfg = ModuleConfig(
        InputsConfig(
            functional=tuple(runs),
            temporal_masks=tuple(masks),
            run_stems=("sub-01_task-movie_run-1", "sub-01_task-movie_run-2"),
            run_entities=({"task": "movie", "run": "1"}, {"task": "movie", "run": "2"}),
            events=(None, None),
            domain="volume",
            space="MNI152NLin6Asym",
            smoothing_mm=0,
        ),
        OutputConfig(
            tmp_path / "out", tmp_path / "work", "sub-01_space-MNI152NLin6Asym_smoothing-0mm"
        ),
        definition="movie",
        tasks=("movie",),
        inclusion=InclusionConfig(2, 0.5, 0, 0.0, 1.0, 2, 4),
        low_rank_options=LowRankConfig(3, 2, 0),
    )

    result = _execute(cfg)

    image = nib.load(str(result["spatial_factor"]))
    assert result["spatial_factor"].name.endswith("_desc-iscSpatial_bold.nii")
    assert image.shape == (2, 2, 2, 4)
    manifest = yaml.safe_load(result["manifest"].read_text())
    assert manifest["weighting"] == "equal"
    assert len(manifest["outputs"]["temporal_factors"]) == 2


def test_module_rejects_an_empty_task_list(tmp_path: Path) -> None:
    cfg = ModuleConfig(
        InputsConfig((), (), (), (), (), "surface", "fsnative", 2),
        OutputConfig(tmp_path / "out", tmp_path / "work", "sub-01"),
        definition="movie",
        tasks=(),
    )
    runner = Runner(module_name="isc", container=None, binds=(), logger=logging.getLogger())

    with pytest.raises(ValueError, match="matched task"):
        build_module(cfg, runner)
