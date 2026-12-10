"""Select fROI locations within a parcel and measure evaluation maps there.

All arrays are flat over the locations of one space: grid voxels for volumes,
or left then right vertices for surfaces.
"""

from __future__ import annotations

import math

import numpy as np

from .inference import adjust_p, t_to_p, t_to_z


def statistic_values(maps: dict[str, np.ndarray], statistic: str) -> np.ndarray:
    """Return one statistic from a source's maps, deriving z from t and DOF."""
    if statistic == "z":
        return t_to_z(maps["t"], maps["dof"])
    return np.asarray(maps[statistic], dtype=np.float64)


def selection_score(maps: dict[str, np.ndarray], statistic: str, sign: str) -> np.ndarray:
    """Return a score where larger values are better candidates for selection."""
    values = statistic_values(maps, statistic)
    if sign == "positive":
        return values
    if sign == "negative":
        return -values
    if sign == "absolute":
        return np.abs(values)
    raise ValueError(f"Unknown sign: {sign}")


def select_locations(
    score: np.ndarray,
    region: np.ndarray,
    criterion: dict,
    *,
    maps: dict[str, np.ndarray] | None = None,
    sign: str = "positive",
) -> np.ndarray:
    """Return a boolean mask of the selected locations inside ``region``.

    Only locations with a finite score are candidates. ``top_percent`` keeps
    ``ceil(percent × candidates / 100)`` locations and ``top_count`` keeps at
    most that many; ties at the cutoff are broken by location order.
    ``threshold`` keeps scores strictly above its value. ``minimum_percent``
    (of this region's candidates) and ``minimum_count`` set a floor: the
    region's top locations up to the larger floor are kept too, so the
    threshold relaxes when too few locations pass it. ``p`` computes p
    from the contrast's t and DOF maps (passed as ``maps``) and corrects it
    over the candidates in this region.
    """
    score = np.asarray(score, dtype=np.float64)
    candidates = np.asarray(region, dtype=bool) & np.isfinite(score)
    selected = np.zeros(score.shape, dtype=bool)
    indices = np.flatnonzero(candidates)
    if not indices.size:
        return selected
    ((kind, setting),) = criterion.items()
    if kind in {"top_percent", "top_count"}:
        count = (
            math.ceil(indices.size * setting / 100)
            if kind == "top_percent"
            else min(int(setting), indices.size)
        )
        order = np.argsort(-score[indices], kind="stable")
        selected[indices[order[:count]]] = True
    elif kind == "threshold":
        selected[indices] = score[indices] > setting["value"]
        percent = setting.get("minimum_percent")
        count = max(
            math.ceil(indices.size * percent / 100) if percent is not None else 0,
            min(int(setting.get("minimum_count", 0)), indices.size),
        )
        if count:
            # Relax the threshold to keep the region's top locations when too few pass.
            order = np.argsort(-score[indices], kind="stable")
            selected[indices[order[:count]]] = True
    elif kind == "p":
        if maps is None:
            raise ValueError("A p criterion needs the source's t and DOF maps")
        p = t_to_p(maps["t"][indices], maps["dof"][indices], sign)
        adjusted = adjust_p(p, setting["correction"])
        selected[indices] = np.nan_to_num(adjusted, nan=1.0) < setting["value"]
    else:
        raise ValueError(f"Unknown selection criterion: {kind}")
    return selected


def location_weights(selected: np.ndarray, score: np.ndarray, weighting: str) -> np.ndarray:
    """Return each location's weight in the regional average.

    ``binary`` gives every selected location weight 1. ``continuous`` weights a
    selected location by its score, and selected locations with a nonpositive
    score get weight 0.
    """
    selected = np.asarray(selected, dtype=bool)
    if weighting == "binary":
        return selected.astype(np.float64)
    if weighting == "continuous":
        return np.where(selected, np.maximum(np.nan_to_num(score, nan=0.0), 0.0), 0.0)
    raise ValueError(f"Unknown weighting: {weighting}")


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> tuple[float, int]:
    """Return the weighted mean of finite values and the number of locations it uses.

    The mean is NaN when no location has both a finite value and positive weight.
    """
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    used = np.isfinite(values) & (weights > 0)
    count = int(used.sum())
    if not count:
        return math.nan, 0
    return float(np.sum(values[used] * weights[used]) / np.sum(weights[used])), count
