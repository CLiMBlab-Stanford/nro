"""p-value conversions and multiple-comparison adjustments."""

from __future__ import annotations

import numpy as np
from scipy import special, stats


def t_to_p(t: np.ndarray, dof: np.ndarray, sign: str) -> np.ndarray:
    """Return one-sided p in the direction of ``sign``, or two-sided p for ``absolute``.

    Locations with non-finite t or DOF get NaN.
    """
    t = np.asarray(t, dtype=np.float64)
    dof = np.asarray(dof, dtype=np.float64)
    valid = np.isfinite(t) & np.isfinite(dof) & (dof > 0)
    result = np.full(np.broadcast(t, dof).shape, np.nan)
    if sign == "positive":
        result[valid] = stats.t.sf(t[valid], dof[valid])
    elif sign == "negative":
        result[valid] = stats.t.cdf(t[valid], dof[valid])
    elif sign == "absolute":
        result[valid] = 2 * stats.t.sf(np.abs(t[valid]), dof[valid])
    else:
        raise ValueError(f"Unknown sign: {sign}")
    return result


def t_to_z(t: np.ndarray, dof: np.ndarray) -> np.ndarray:
    """Convert t to the standard normal value with the same tail probability.

    Works in log space so large t values do not overflow to infinity.
    Locations with non-finite t or DOF get NaN.
    """
    t = np.asarray(t, dtype=np.float64)
    dof = np.asarray(dof, dtype=np.float64)
    valid = np.isfinite(t) & np.isfinite(dof) & (dof > 0)
    result = np.full(np.broadcast(t, dof).shape, np.nan)
    magnitude = np.abs(t[valid])
    log_tail = stats.t.logsf(magnitude, dof[valid])
    result[valid] = np.sign(t[valid]) * -special.ndtri_exp(log_tail)
    return result


def adjust_p(p: np.ndarray, method: str) -> np.ndarray:
    """Return adjusted p values for one family of tests.

    ``fdr`` is the Benjamini–Hochberg step-up adjustment, ``holm`` the Holm
    step-down adjustment, and ``bonferroni`` multiplies by the family size.
    NaN entries are left out of the family and stay NaN.
    """
    p = np.asarray(p, dtype=np.float64)
    result = np.full(p.shape, np.nan)
    valid = np.isfinite(p)
    values = p[valid]
    n = values.size
    if n == 0 or method == "none":
        result[valid] = values
        return result
    order = np.argsort(values, kind="stable")
    ranked = values[order]
    if method == "bonferroni":
        adjusted = np.minimum(ranked * n, 1.0)
    elif method == "holm":
        adjusted = np.minimum(np.maximum.accumulate(ranked * (n - np.arange(n))), 1.0)
    elif method == "fdr":
        scaled = ranked * n / np.arange(1, n + 1)
        adjusted = np.minimum(np.minimum.accumulate(scaled[::-1])[::-1], 1.0)
    else:
        raise ValueError(f"Unknown correction: {method}")
    unranked = np.empty(n)
    unranked[order] = adjusted
    result[valid] = unranked
    return result
