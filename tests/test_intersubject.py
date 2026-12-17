from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from nro.engine.intersubject import (
    TemporalRun,
    intersubject_map,
    manifest_temporal_runs,
    pair_participants,
    pair_runs,
    read_temporal_run,
)

TR = 2.0


def _factors(blocks: list[np.ndarray]) -> tuple[list[np.ndarray], np.ndarray]:
    """Return exact factors with each block equal to Q_r P^T."""
    stacked = np.concatenate(blocks)
    left, values, right = np.linalg.svd(stacked, full_matrices=False)
    temporal = left * values
    spatial = right.T
    splits = np.cumsum([len(block) for block in blocks])[:-1]
    return np.split(temporal, splits), spatial


def _subject(rng, stimulus, frames, locations, offset, coupling):
    """Return data that carry the stimulus starting ``offset`` frames into the run."""
    time = np.arange(frames) - offset
    signal = np.interp(time, np.arange(len(stimulus)), stimulus, left=0.0, right=0.0)
    data = rng.normal(size=(frames, locations)) + np.outer(signal, coupling)
    return data - data.mean(axis=0)


def _run(stem, factor, retained, fingerprint, offset_seconds, repetition_time=TR):
    factor = factor.copy()
    factor[~retained] = np.nan
    return TemporalRun(stem, factor, retained, repetition_time, fingerprint, offset_seconds)


def _expected(source_series, target_series, shift, source_retained, target_retained):
    """Pearson correlations over the shared frames from full series."""
    frames = len(target_series)
    positions = np.arange(frames) + shift
    lower = np.floor(positions).astype(int)
    weight = positions - lower
    whole = abs(shift - round(shift)) < 1e-9
    upper = lower if whole else lower + 1
    inside = (lower >= 0) & (upper < len(source_series))
    keep = np.zeros(frames, dtype=bool)
    keep[inside] = source_retained[lower[inside]] & source_retained[upper[inside]]
    keep &= target_retained
    seed = (1 - weight[keep]) * source_series[lower[keep]] + weight[keep] * source_series[
        upper[keep]
    ]
    target = target_series[keep]
    return np.array([np.corrcoef(seed, column)[0, 1] for column in target.T]), int(keep.sum())


@pytest.mark.parametrize(
    ("source_offset", "target_offset"),
    [(0.0, 0.0), (4.0, 0.0), (1.0, 4.0), (3.3, 0.0)],
    ids=["aligned", "whole-frame", "negative-whole-frame", "fractional"],
)
def test_map_matches_full_realization_with_censoring(source_offset, target_offset) -> None:
    rng = np.random.default_rng(7)
    stimulus = rng.normal(size=30)
    frames, locations = 36, 12
    coupling_a = rng.normal(size=locations)
    coupling_b = rng.normal(size=locations)
    data_a = _subject(rng, stimulus, frames, locations, source_offset / TR, coupling_a)
    data_b = _subject(rng, stimulus, frames, locations, target_offset / TR, coupling_b)
    other_a = rng.normal(size=(20, locations))
    other_b = rng.normal(size=(20, locations))
    retained_a = np.ones(frames, dtype=bool)
    retained_a[[3, 10, 11]] = False
    retained_b = np.ones(frames, dtype=bool)
    retained_b[[0, 15, 20]] = False
    (factor_a, _), spatial_a = _factors([data_a[retained_a], other_a])
    (factor_b, _), spatial_b = _factors([data_b[retained_b], other_b])
    full_a = np.full((frames, factor_a.shape[1]), np.nan)
    full_a[retained_a] = factor_a
    full_b = np.full((frames, factor_b.shape[1]), np.nan)
    full_b[retained_b] = factor_b
    source = [
        _run("a_run-1", full_a, retained_a, "story", source_offset),
        _run("a_run-2", np.zeros((20, factor_a.shape[1])), np.ones(20, bool), "other-a", 0.0),
    ]
    target = [_run("b_run-1", full_b, retained_b, "story", target_offset)]
    seed = 4

    values, report = intersubject_map(source, spatial_a[seed], target, spatial_b)

    series_a = np.where(retained_a[:, None], data_a, np.nan)
    series_b = np.where(retained_b[:, None], data_b, np.nan)
    shift = (source_offset - target_offset) / TR
    expected, shared = _expected(series_a[:, seed], series_b, shift, retained_a, retained_b)
    np.testing.assert_allclose(values, expected, atol=1e-8)
    assert report.shared_frames == shared
    assert report.public()["paired_runs"] == 1
    assert report.paired[0]["shift_frames"] == pytest.approx(shift)


def test_one_pairing_serves_every_seed() -> None:
    rng = np.random.default_rng(11)
    stimulus = rng.normal(size=30)
    frames, locations = 36, 12
    data_a = _subject(rng, stimulus, frames, locations, 0.0, rng.normal(size=locations))
    data_b = _subject(rng, stimulus, frames, locations, 1.0, rng.normal(size=locations))
    retained_a = np.ones(frames, dtype=bool)
    retained_a[[5, 6]] = False
    retained_b = np.ones(frames, dtype=bool)
    retained_b[[2, 30]] = False
    (factor_a,), spatial_a = _factors([data_a[retained_a]])
    (factor_b,), spatial_b = _factors([data_b[retained_b]])
    full_a = np.full((frames, factor_a.shape[1]), np.nan)
    full_a[retained_a] = factor_a
    full_b = np.full((frames, factor_b.shape[1]), np.nan)
    full_b[retained_b] = factor_b
    source = [_run("a_run-1", full_a, retained_a, "story", 0.0)]
    target = [_run("b_run-1", full_b, retained_b, "story", TR)]

    pairing = pair_participants(source, target, spatial_b)

    series_a = np.where(retained_a[:, None], data_a, np.nan)
    series_b = np.where(retained_b[:, None], data_b, np.nan)
    for seed in range(locations):
        expected, shared = _expected(series_a[:, seed], series_b, -1.0, retained_a, retained_b)
        np.testing.assert_allclose(pairing.map(spatial_a[seed]), expected, atol=1e-8)
    assert pairing.report.shared_frames == shared


def test_pairing_requires_matching_fingerprints_and_repetition_times() -> None:
    def run(stem, fingerprint, repetition_time=TR):
        return TemporalRun(
            stem, np.zeros((4, 2)), np.ones(4, bool), repetition_time, fingerprint, 0
        )

    source = [run("a1", "x"), run("a2", None), run("a3", "y"), run("a4", "z")]
    target = [run("b1", "y"), run("b2", "x"), run("b3", "z", 1.5), run("b4", "w")]

    pairs, skipped = pair_runs(source, target)

    assert [(a.stem, b.stem) for a, b in pairs] == [("a1", "b2"), ("a3", "b1")]
    reasons = {item.get("run") or item.get("target"): item["reason"] for item in skipped}
    assert reasons == {
        "a2": "source run has no events fingerprint",
        "a4": "repetition times differ",
        "b4": "no source run with matching events",
    }


def test_unpaired_participants_give_nan_maps() -> None:
    source = [TemporalRun("a", np.ones((4, 2)), np.ones(4, bool), TR, "x", 0.0)]
    target = [TemporalRun("b", np.ones((4, 2)), np.ones(4, bool), TR, "y", 0.0)]

    values, report = intersubject_map(source, np.ones(2), target, np.ones((3, 2)))

    assert np.isnan(values).all()
    assert report.shared_frames == 0 and len(report.skipped) == 2


def test_reads_tables_and_sidecars_named_by_a_manifest(tmp_path: Path) -> None:
    table = (
        tmp_path
        / "sub-01_task-a_run-1_space-fsnative_smoothing-0mm_desc-iscTemporal_timeseries.tsv"
    )
    table.write_text("retained\tcomponent_000\tcomponent_001\n1\t0.5\t-1.0\n0\tn/a\tn/a\n")
    sidecar = table.with_suffix(".json")
    sidecar.write_text(
        json.dumps(
            {
                "RunStem": "sub-01_task-a_run-1",
                "RepetitionTime": 0.8,
                "EventsFingerprint": "abc",
                "EventsOffsetSeconds": 1.5,
            }
        )
    )
    document = {
        "functional_runs": {
            "included": [{"temporal_factor": table.name, "temporal_factor_sidecar": sidecar.name}]
        }
    }

    (run,) = manifest_temporal_runs(document, tmp_path / "manifest.yaml")

    assert run.stem == read_temporal_run(table, sidecar).stem == "sub-01_task-a_run-1"
    assert run.retained.tolist() == [True, False]
    np.testing.assert_array_equal(run.factor[0], [0.5, -1.0])
    assert np.isnan(run.factor[1]).all()
    assert (run.repetition_time, run.fingerprint, run.offset_seconds) == (0.8, "abc", 1.5)
