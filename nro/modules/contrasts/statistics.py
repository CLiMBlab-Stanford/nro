"""Compact GLS fits and linear summaries retaining original-run covariance."""

import numpy as np
from scipy import linalg

from nro.engine.linear_estimates import Estimate, RunFit, aggregate, linear_combination

__all__ = [
    "Estimate",
    "RunFit",
    "UnidentifiableDesignError",
    "aggregate",
    "fit_glm",
    "linear_combination",
    "nuisance_components",
    "percent_signal_change",
]


class UnidentifiableDesignError(ValueError):
    """The selected frames cannot identify the temporal model with residual DOF."""


def percent_signal_change(data: np.ndarray, retained: np.ndarray) -> tuple[np.ndarray, int]:
    """Scale each spatial series to percent of its retained-frame temporal mean.

    Finite locations with a positive mean are centered at zero. Locations
    outside the acquired signal mask receive an all-zero series so their
    published effect and variance remain invalid rather than infinite.
    """
    values = np.asarray(data)
    retained = np.asarray(retained, dtype=bool)
    if values.ndim != 2 or values.shape[0] != len(retained) or not retained.any():
        raise ValueError("Response scaling requires aligned data and retained frames")
    if not np.all(np.isfinite(values[retained])):
        raise ValueError("Response scaling requires finite retained data")
    means = np.mean(values[retained], axis=0, dtype=np.float64)
    scales = np.divide(100.0, means, out=np.zeros_like(means), where=means > 0)
    valid = np.isfinite(scales) & (scales > 0)
    scaled = np.zeros(values.shape, dtype=np.float32)
    scaled[:, valid] = values[:, valid] * scales[valid] - 100.0
    return scaled, int((~valid).sum())


def nuisance_components(
    task: np.ndarray,
    nuisance: np.ndarray,
    *,
    variance_target: float,
    minimum_rank: int,
    minimum_fraction: float,
) -> tuple[np.ndarray, dict]:
    """Select nuisance PCs within the residual-rank budget of exact predictors.

    PCs are fitted jointly with task regressors, not made task-orthogonal. This
    retains adjusted task coefficients in their original model parameterization.
    """
    n = task.shape[0]
    exact_rank = int(np.linalg.matrix_rank(task)) if task.shape[1] else 0
    remaining = n - exact_rank
    if remaining <= 0:
        raise UnidentifiableDesignError("First-level model leaves no residual temporal dimensions")
    if not 0 < variance_target <= 1 or minimum_rank < 0 or not 0 <= minimum_fraction <= 1:
        raise ValueError("Invalid nuisance rank protection settings")
    cap = max(0, remaining - max(minimum_rank, int(np.ceil(minimum_fraction * remaining))))
    scales = np.sqrt(np.mean(nuisance**2, axis=0))
    selected = scales > np.finfo(float).eps
    scaled = nuisance[:, selected] / scales[selected]
    if scaled.shape[1]:
        u, s, _ = linalg.svd(scaled, full_matrices=False)
        nonzero = s > max(scaled.shape) * np.finfo(float).eps * s[0]
        u, s = u[:, nonzero], s[nonzero]
        cumulative = np.cumsum(s**2) / np.sum(s**2)
        requested = int(np.searchsorted(cumulative, variance_target) + 1)
        count = min(requested, cap)
        components = u[:, :count]
        # Remove PCs redundant with the exact model; never perturb task columns.
        kept = []
        rank = exact_rank
        for column in components.T:
            candidate = np.column_stack((task, *kept, column))
            new_rank = np.linalg.matrix_rank(candidate)
            if new_rank > rank:
                kept.append(column)
                rank = new_rank
        components = np.column_stack(kept) if kept else np.empty((n, 0))
        explained = float(cumulative[count - 1]) if count else 0.0
    else:
        components = np.empty((n, 0))
        requested = 0
        explained = 0.0
    return components, {
        "ExactRank": int(exact_rank),
        "PostExactRank": remaining,
        "NuisancePCs": components.shape[1],
        "RequestedNuisancePCs": requested,
        "NuisanceVarianceExplained": explained,
        "NuisanceRankCap": cap,
    }


def fit_glm(
    data: np.ndarray,
    design: np.ndarray,
    *,
    retained: np.ndarray,
    ar_grid: np.ndarray,
    block_size: int = 2048,
) -> RunFit:
    """Fit OLS or finite-grid AR(1) REML on uncensored acquisition frames.

    Data have full-time rows and spatial columns; design contains retained rows.
    No temporal filter is applied. Censor gaps enter the AR covariance at their original
    integer lags. A singleton zero AR grid gives OLS. Inference is conditional on
    the estimated group; it is not an exact small-sample t law for estimated AR.
    """
    data, design = np.asarray(data), np.asarray(design, dtype=np.float64)
    retained = np.asarray(retained, dtype=bool)
    grid = np.asarray(ar_grid, dtype=float)
    if data.ndim != 2 or data.shape[0] != len(retained) or not np.all(np.isfinite(data[retained])):
        raise ValueError("GLM requires finite, aligned retained data")
    if design.shape[0] != retained.sum():
        raise ValueError("Design and retained frames disagree")
    if grid.ndim != 1 or not len(grid) or np.any(~np.isfinite(grid) | (np.abs(grid) >= 1)):
        raise ValueError("AR(1) coefficients must lie strictly between -1 and 1")
    if design.shape[1] and np.linalg.matrix_rank(design) != design.shape[1]:
        raise ValueError("Fit design must contain independent columns")
    dof = design.shape[0] - design.shape[1]
    if dof <= 0 or block_size < 1:
        raise ValueError("Fit needs positive residual DOF and block size")
    indices = np.flatnonzero(retained)
    lags = np.abs(indices[:, None] - indices[None, :])
    kernels, covariances = [], []
    for rho in grid:
        correlation = rho**lags
        chol = linalg.cholesky(correlation, lower=True)
        white_design = linalg.solve_triangular(chol, design, lower=True)
        q, r = linalg.qr(white_design, mode="economic")
        inverse_r = linalg.solve_triangular(r, np.eye(design.shape[1]))
        covariance = inverse_r @ inverse_r.T
        operator = inverse_r @ q.T
        penalty = 2 * (np.log(np.diag(chol)).sum() + np.log(np.abs(np.diag(r))).sum())
        kernels.append((chol, white_design, operator, penalty))
        covariances.append(covariance)
    beta = np.empty((design.shape[1], data.shape[1]), dtype=np.float32)
    residual_variance = np.empty(data.shape[1], dtype=np.float32)
    groups = np.empty(data.shape[1], dtype=np.int32)
    for start in range(0, data.shape[1], block_size):
        stop = min(start + block_size, data.shape[1])
        values = np.asarray(data[retained, start:stop], dtype=np.float64)
        best = np.full(stop - start, np.inf)
        for group, (chol, white_design, operator, penalty) in enumerate(kernels):
            white = linalg.solve_triangular(chol, values, lower=True)
            coefficients = operator @ white
            residual = white - white_design @ coefficients
            scale = np.sum(residual**2, axis=0) / dof
            objective = dof * np.log(np.maximum(scale, np.finfo(float).tiny)) + penalty
            take = objective < best
            best[take] = objective[take]
            beta[:, start:stop][:, take] = coefficients[:, take]
            residual_variance[start:stop][take] = scale[take]
            groups[start:stop][take] = group
    return RunFit(beta, residual_variance, groups, np.asarray(covariances), float(dof), grid)
