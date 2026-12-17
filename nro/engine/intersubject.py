"""Compute intersubject seed maps from published low-rank factors.

Each participant's ``isc`` output approximates the standardized retained data of
each run as ``Q P^T``: ``P`` is the spatial factor, with one row per location,
and ``Q`` is the per-run temporal factor, with one row per acquired volume. A
seed in participant ``a`` against every location in participant ``b`` needs
only these factors:

1. Pair runs of ``a`` and ``b`` whose events fingerprints are equal and whose
   repetition times agree.
2. Align each pair on the target's frames. The source frame for target frame
   ``j`` is ``j + (offset_a - offset_b) / TR``, where the offsets are the
   runs' recorded first event onsets. A whole-frame shift moves rows; any other
   shift interpolates ``Q_a`` linearly between neighbouring frames.
3. Keep the shared frames ``m``: aligned frames that both runs retained and
   that lie inside both runs.
4. Correlate the seed time course ``x = Q_a[m] p_a`` with ``Q_b[m] P_b^T``
   over ``m``. Every product after the frame alignment has width ``k + 1``.

Centering is joint over all shared frames of all paired runs, so a pair
contributes its frames to one mean rather than being recentered on its own.
The published runs are already centered per run before the fit; the joint
mean removes what censoring and alignment leave.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# A shift within this fraction of a frame of a whole number counts as whole.
WHOLE_FRAME_TOLERANCE = 1e-6
# Locations whose norm falls below this fraction of the largest norm get NaN.
RELATIVE_NORM_TOLERANCE = 1e-9


@dataclass(frozen=True)
class TemporalRun:
    """One run's temporal factor and the metadata used to pair it.

    ``factor`` has one row per acquired volume and NaN on censored rows;
    ``retained`` marks the retained rows.
    """

    stem: str
    factor: np.ndarray
    retained: np.ndarray
    repetition_time: float
    fingerprint: str | None
    offset_seconds: float | None


@dataclass(frozen=True)
class PairingReport:
    """How the runs of two participants were paired for one map."""

    paired: tuple[dict[str, object], ...]
    skipped: tuple[dict[str, str], ...]
    shared_frames: int

    def public(self) -> dict[str, object]:
        """Describe the pairing with run stems, counts, and reasons."""
        return {
            "paired_runs": len(self.paired),
            "shared_frames": self.shared_frames,
            "paired": [dict(item) for item in self.paired],
            "skipped": [dict(item) for item in self.skipped],
        }


def read_temporal_run(table: Path, sidecar: Path) -> TemporalRun:
    """Read one temporal-factor TSV and its JSON sidecar."""
    metadata = json.loads(Path(sidecar).read_text(encoding="utf-8"))
    lines = Path(table).read_text(encoding="utf-8").splitlines()
    header = lines[0].split("\t")
    if header[0] != "retained":
        raise ValueError(f"Temporal factor lacks a leading retained column: {table}")
    rows = [line.split("\t") for line in lines[1:] if line]
    retained = np.array([row[0] == "1" for row in rows], dtype=bool)
    factor = np.array(
        [[math.nan if value == "n/a" else float(value) for value in row[1:]] for row in rows],
        dtype=np.float64,
    ).reshape(len(rows), len(header) - 1)
    offset = metadata.get("EventsOffsetSeconds")
    return TemporalRun(
        stem=str(metadata.get("RunStem") or Path(table).name),
        factor=factor,
        retained=retained,
        repetition_time=float(metadata["RepetitionTime"]),
        fingerprint=metadata.get("EventsFingerprint") or None,
        offset_seconds=None if offset is None else float(offset),
    )


def manifest_temporal_runs(document: Mapping[str, object], manifest: Path) -> list[TemporalRun]:
    """Read every included run's temporal factor named by an ``isc`` manifest.

    Relative paths resolve against the manifest's directory.
    """
    runs = []
    for record in document["functional_runs"]["included"]:  # type: ignore[index]
        paths = []
        for key in ("temporal_factor", "temporal_factor_sidecar"):
            path = Path(str(record[key])).expanduser()
            paths.append(path if path.is_absolute() else Path(manifest).parent / path)
        runs.append(read_temporal_run(*paths))
    return runs


def pair_runs(
    source: Iterable[TemporalRun], target: Iterable[TemporalRun]
) -> tuple[list[tuple[TemporalRun, TemporalRun]], list[dict[str, str]]]:
    """Pair runs with equal, non-null events fingerprints.

    Each source run pairs with at most one target run, the first unpaired one
    with its fingerprint. Runs without a fingerprint, runs without a partner,
    and pairs whose repetition times differ are reported as skipped.
    """
    pairs = []
    skipped = []
    remaining = list(target)
    for run in source:
        if run.fingerprint is None:
            skipped.append({"run": run.stem, "reason": "source run has no events fingerprint"})
            continue
        partner = next((item for item in remaining if item.fingerprint == run.fingerprint), None)
        if partner is None:
            skipped.append({"run": run.stem, "reason": "no target run with matching events"})
            continue
        remaining.remove(partner)
        if not math.isclose(run.repetition_time, partner.repetition_time, rel_tol=1e-6):
            skipped.append(
                {
                    "run": run.stem,
                    "target": partner.stem,
                    "reason": "repetition times differ",
                }
            )
            continue
        pairs.append((run, partner))
    for run in remaining:
        reason = (
            "target run has no events fingerprint"
            if run.fingerprint is None
            else "no source run with matching events"
        )
        skipped.append({"target": run.stem, "reason": reason})
    return pairs, skipped


def align_source(source: TemporalRun, target: TemporalRun) -> tuple[np.ndarray, np.ndarray, float]:
    """Resample the source factor onto the target's frames.

    Returns the aligned factor (one row per target frame), the mask of target
    frames that are inside the source run and drawn only from retained source
    frames, and the shift in source frames.
    """
    shift = ((source.offset_seconds or 0.0) - (target.offset_seconds or 0.0)) / (
        target.repetition_time
    )
    frames = target.factor.shape[0]
    count = source.factor.shape[0]
    positions = np.arange(frames, dtype=np.float64) + shift
    aligned = np.full((frames, source.factor.shape[1]), np.nan)
    valid = np.zeros(frames, dtype=bool)
    if abs(shift - round(shift)) <= WHOLE_FRAME_TOLERANCE:
        indices = np.arange(frames) + int(round(shift))
        inside = (indices >= 0) & (indices < count)
        keep = inside.copy()
        keep[inside] = source.retained[indices[inside]]
        aligned[keep] = source.factor[indices[keep]]
        return aligned, keep, shift
    lower = np.floor(positions).astype(int)
    weight = positions - lower
    inside = (lower >= 0) & (lower + 1 < count)
    valid[inside] = source.retained[lower[inside]] & source.retained[lower[inside] + 1]
    rows = lower[valid]
    fraction = weight[valid, None]
    aligned[valid] = (1 - fraction) * source.factor[rows] + fraction * source.factor[rows + 1]
    return aligned, valid, shift


def shared_frames(
    source: Iterable[TemporalRun], target: Iterable[TemporalRun]
) -> tuple[np.ndarray, np.ndarray, PairingReport]:
    """Return aligned source and target factors over the shared frames ``m``.

    The rows of both arrays follow the paired runs in source order and, within
    a pair, the target's frame order.
    """
    pairs, skipped = pair_runs(source, target)
    source_rows = []
    target_rows = []
    paired = []
    for run, partner in pairs:
        aligned, valid, shift = align_source(run, partner)
        keep = valid & partner.retained
        if not keep.any():
            skipped.append(
                {"run": run.stem, "target": partner.stem, "reason": "no shared retained frames"}
            )
            continue
        source_rows.append(aligned[keep])
        target_rows.append(partner.factor[keep])
        paired.append(
            {
                "run": run.stem,
                "target": partner.stem,
                "shift_frames": round(float(shift), 6),
                "shared_frames": int(keep.sum()),
            }
        )
    width_a = next(iter(source_rows), np.zeros((0, 0))).shape[1]
    width_b = next(iter(target_rows), np.zeros((0, 0))).shape[1]
    stacked_a = np.concatenate(source_rows) if source_rows else np.zeros((0, width_a))
    stacked_b = np.concatenate(target_rows) if target_rows else np.zeros((0, width_b))
    report = PairingReport(tuple(paired), tuple(skipped), int(stacked_a.shape[0]))
    return stacked_a, stacked_b, report


@dataclass(frozen=True)
class IntersubjectPairing:
    """The seed-independent part of an intersubject map for one pair of participants.

    Build it once with `pair_participants` and call `map` for each seed. The
    shared frames, the centered target factor, and the target location norms
    depend only on the two participants, so they are computed once.
    """

    source_factor: np.ndarray
    centered_target: np.ndarray
    spatial: np.ndarray
    norms: np.ndarray
    usable: np.ndarray
    report: PairingReport

    def map(self, seed_row: np.ndarray) -> np.ndarray:
        """Correlate a source seed with every target location over the shared frames."""
        values = np.full(self.spatial.shape[0], np.nan)
        if self.report.shared_frames < 2:
            return values
        seed = self.source_factor @ np.asarray(seed_row, dtype=np.float64)
        seed -= seed.mean()
        seed_norm = float(np.linalg.norm(seed))
        if seed_norm == 0 or not np.isfinite(seed_norm):
            return values
        covariance = self.spatial[self.usable] @ (self.centered_target.T @ seed)
        values[self.usable] = covariance / (seed_norm * self.norms[self.usable])
        return np.clip(values, -1.0, 1.0, where=self.usable, out=values)


def pair_participants(
    source_runs: Iterable[TemporalRun],
    target_runs: Iterable[TemporalRun],
    target_spatial: np.ndarray,
) -> IntersubjectPairing:
    """Compute the seed-independent part of the intersubject maps from source to target."""
    source_factor, target_factor, report = shared_frames(source_runs, target_runs)
    spatial = np.asarray(target_spatial, dtype=np.float64)
    usable = np.zeros(spatial.shape[0], dtype=bool)
    norms = np.zeros(spatial.shape[0])
    centered = target_factor
    if report.shared_frames >= 2:
        centered = target_factor - target_factor.mean(axis=0, keepdims=True)
        # Location norms over m are the rows of P_b L, with G = L L^T.
        eigenvalues, eigenvectors = np.linalg.eigh(centered.T @ centered)
        root = eigenvectors * np.sqrt(np.clip(eigenvalues, 0.0, None))
        norms = np.linalg.norm(spatial @ root, axis=1)
        finite = np.isfinite(norms)
        largest = float(norms[finite].max()) if finite.any() else 0.0
        usable = finite & (norms > largest * RELATIVE_NORM_TOLERANCE) & (norms > 0)
    return IntersubjectPairing(source_factor, centered, spatial, norms, usable, report)


def intersubject_map(
    source_runs: Iterable[TemporalRun],
    seed_row: np.ndarray,
    target_runs: Iterable[TemporalRun],
    target_spatial: np.ndarray,
) -> tuple[np.ndarray, PairingReport]:
    """Correlate a source seed with every target location over the shared frames.

    ``seed_row`` is the seed's row of the source spatial factor ``P_a`` (or a
    mean of rows), and ``target_spatial`` is ``P_b`` with one row per location.
    Locations with zero norm over the shared frames, and every location when
    fewer than two frames are shared or the seed has zero norm, are NaN.
    """
    pairing = pair_participants(source_runs, target_runs, target_spatial)
    return pairing.map(seed_row), pairing.report
