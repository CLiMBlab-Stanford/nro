"""Linear GLM estimates on compact run fits, keeping covariance across shared runs.

`contrasts` writes these fits and their summary recipes. Downstream modules use
the same functions to rebuild summaries over a subset of runs.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class RunFit:
    """Coefficient estimates with shared/grouped normalized covariance.

    Columns of beta index spatial locations. Each location selects a covariance
    matrix through groups and multiplies it by its residual variance. DOF are
    conditional on the selected temporal correlation model.
    """

    beta: np.ndarray
    residual_variance: np.ndarray
    groups: np.ndarray
    covariance: np.ndarray
    dof: float
    ar_coefficients: np.ndarray

    def variance(self, coefficients: np.ndarray) -> np.ndarray:
        """Evaluate a linear combination's variance at each spatial location."""
        weights = np.asarray(coefficients, dtype=np.float64)
        if weights.ndim == 1:
            weights = np.broadcast_to(weights[:, None], self.beta.shape)
        if weights.shape != self.beta.shape:
            raise ValueError("Contrast coefficient dimensions differ from run estimates")
        result = np.zeros(self.beta.shape[1], dtype=np.float64)
        for group, covariance in enumerate(self.covariance):
            selected = self.groups == group
            w = weights[:, selected]
            result[selected] = np.einsum("iv,ij,jv->v", w, covariance, w)
        return np.maximum(result, 0) * self.residual_variance


@dataclass
class Estimate:
    """A linear effect represented on independent original-run coefficients.

    Keys identify source fits, not intermediate sessions. Combining coefficients
    before evaluating variance preserves covariance through nested summaries.
    """

    coefficients: dict[str, np.ndarray]

    def evaluate(self, fits: dict[str, RunFit]) -> dict[str, np.ndarray]:
        """Return effect, variance, t and Satterthwaite DOF arrays.

        Undefined zero-variance locations receive NaN t/DOF in published maps.
        Noise groups and precision weights are treated as fixed.
        """
        if not self.coefficients:
            raise ValueError("An estimate needs at least one source run")
        n_locations = fits[next(iter(self.coefficients))].beta.shape[1]
        effect = np.zeros(n_locations)
        variance = np.zeros(n_locations)
        denominator = np.zeros(n_locations)
        for key, weights in self.coefficients.items():
            fit = fits[key]
            weights = np.asarray(weights)
            if weights.ndim == 1:
                weights = weights[:, None]
            effect += np.sum(weights * fit.beta, axis=0)
            contribution = fit.variance(weights if weights.shape[1] != 1 else weights[:, 0])
            variance += contribution
            denominator += contribution**2 / fit.dof
        valid = (variance > 0) & (denominator > 0) & np.isfinite(effect)
        dof = np.divide(variance**2, denominator, out=np.full(n_locations, np.nan), where=valid)
        t = np.divide(effect, np.sqrt(variance), out=np.full(n_locations, np.nan), where=valid)
        return {"effect": effect, "variance": variance, "t": t, "dof": dof}


def linear_combination(estimates: list[Estimate], weights: list[float | np.ndarray]) -> Estimate:
    """Combine effects, adding coefficients from shared runs before uncertainty."""
    if len(estimates) != len(weights) or not estimates:
        raise ValueError("Provide matching nonempty estimates and weights")
    combined: dict[str, np.ndarray] = {}
    for estimate, weight in zip(estimates, weights):
        for key, coefficients in estimate.coefficients.items():
            values = np.asarray(coefficients)
            if values.ndim == 1:
                values = values[:, None]
            contribution = values * np.asarray(weight)
            combined[key] = combined.get(key, 0) + contribution
    return Estimate(combined)


def aggregate(
    estimates: list[Estimate], fits: dict[str, RunFit], *, weighting: str = "equal"
) -> Estimate:
    """Pool available effects, rejecting overlapping source runs within a pool.

    Equal weights define an arithmetic mean. Precision weights use marginal
    estimated variances; subsequent inference conditions on those weights.
    """
    if not estimates:
        raise ValueError("Cannot aggregate an absent condition")
    keys = [key for estimate in estimates for key in estimate.coefficients]
    if len(set(keys)) != len(keys):
        raise ValueError("Aggregation would count a source run more than once")
    if weighting == "equal":
        weights = [1 / len(estimates)] * len(estimates)
    elif weighting == "precision":
        variances = np.array([estimate.evaluate(fits)["variance"] for estimate in estimates])
        valid = np.isfinite(variances) & (variances > 0)
        precision = np.divide(1, variances, out=np.zeros_like(variances), where=valid)
        total = precision.sum(axis=0)
        weights = list(np.divide(precision, total, out=np.zeros_like(precision), where=total > 0))
    else:
        raise ValueError(f"Unknown aggregation weighting: {weighting}")
    return linear_combination(estimates, weights)


def load_fit(record: dict, spatial_slice: slice = slice(None)) -> RunFit:
    """Read only a spatial block of a saved fit using memory-mapped arrays."""
    arrays = {
        name: np.load(path, mmap_mode="r", allow_pickle=False)
        for name, path in record["arrays"].items()
    }
    return RunFit(
        arrays["beta"][:, spatial_slice],
        arrays["residual_variance"][spatial_slice],
        arrays["groups"][spatial_slice],
        arrays["covariance"],
        record["dof"],
        arrays["ar_coefficients"],
    )


def evaluate_recipe(recipe: dict, fits: dict) -> Estimate:
    """Resolve a summary recipe on one spatial block of compact source fits."""
    if recipe["kind"] == "run":
        return Estimate({recipe["run"]: np.asarray(recipe["weights"])})
    estimates = [evaluate_recipe(child, fits) for child in recipe["inputs"]]
    if recipe["kind"] == "linear":
        return linear_combination(estimates, recipe["weights"])
    return aggregate(estimates, fits, weighting=recipe["kind"])


def evaluate_maps(recipe: dict, sources: dict, *, block_size: int) -> dict[str, np.ndarray]:
    """Stream original-run covariance into a constant number of scalar-map buffers."""
    first = load_fit(next(iter(sources.values())))
    n_locations = first.beta.shape[1]
    result = {
        name: np.empty(n_locations, dtype=np.float32) for name in ("effect", "variance", "t", "dof")
    }
    for start in range(0, n_locations, block_size):
        block = slice(start, min(start + block_size, n_locations))
        fits = {key: load_fit(record, block) for key, record in sources.items()}
        values = evaluate_recipe(recipe, fits).evaluate(fits)
        for name, array in values.items():
            result[name][block] = array
    return result


def recipe_runs(recipe: dict) -> frozenset[str]:
    """Return the keys of the source runs a summary recipe reads."""
    if recipe["kind"] == "run":
        return frozenset((recipe["run"],))
    return frozenset(key for child in recipe["inputs"] for key in recipe_runs(child))


def restrict_recipe(recipe: dict, runs: frozenset[str] | set[str]) -> dict | None:
    """Rebuild a summary recipe as if only ``runs`` had been fitted.

    Pooled nodes keep their weighting rule and drop excluded runs, so equal
    weights are recomputed over the runs that remain. A linear combination that
    loses any term returns None, as `contrasts` omits a contrast with a missing
    condition. None also means no selected run contributes to the recipe.
    """
    if recipe["kind"] == "run":
        return recipe if recipe["run"] in runs else None
    children = [restrict_recipe(child, runs) for child in recipe["inputs"]]
    if recipe["kind"] == "linear":
        if any(child is None for child in children):
            return None
        return {**recipe, "inputs": children}
    kept = [child for child in children if child is not None]
    return {**recipe, "inputs": kept} if kept else None
